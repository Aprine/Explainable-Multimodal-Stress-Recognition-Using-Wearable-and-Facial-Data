"""Evaluate UBFC-Phys random forests with nested, participant-grouped validation."""

import argparse
import csv
import json
import math
import platform
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import file_digest
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import precision_recall_fscore_support

from build_grouped_splits import INNER_FOLD_COUNT, SEED, make_plan, participant_order
from extract_single_modality import FEATURE_COLUMNS, TASK_LABELS, TASK_SECONDS, WINDOW_SECONDS


LABELS = (0, 1)
PHYSIOLOGY_COLUMNS = (*FEATURE_COLUMNS['bvp'], *FEATURE_COLUMNS['eda'])
GRID = [dict(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf)
        for trees, depth, leaf in product((200, 500), (8, None), (2, 5))]


def native_windows(path, columns):
    """Read rows already validated by make_plan, retaining only accepted predictors."""
    windows = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if row['quality_status'] == 'ok':
                windows[row['participant']].append((row['task'], int(row['native_window_start_s']),
                                                    tuple(float(row[col]) for col in columns)))
    return windows


def physiology_windows(paths, participants):
    """Require verified alignment for the combined BVP and EDA model."""
    windows, seen = defaultdict(list), set()
    time_basis = None
    required = {'participant', 'task', 'source', 'window_start_s', 'window_end_s', 'alignment_status',
                'alignment_note', 'bvp_quality', 'eda_quality', *PHYSIOLOGY_COLUMNS}
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f'{path.name} does not match the alignment export schema.')
            for row in reader:
                participant, task = row['participant'], row['task']
                if participant not in participants or task not in TASK_LABELS:
                    raise ValueError(f'{path.name} contains an unknown participant or task.')
                if row['alignment_status'] != 'verified' or not row['alignment_note'].strip():
                    raise ValueError(f'{path.name} lacks documented, verified alignment for {participant}/{task}.')
                if row['source'] == 'video':
                    row_basis = 'video_first_frame'
                elif row['source'] == 'physiology' and row.get('window_time_basis') == 'bvp_first_sample':
                    Fraction(row['eda_minus_bvp_start_s'])
                    row_basis = 'bvp_first_sample'
                else:
                    raise ValueError(f'{path.name} contains an unsupported alignment source.')
                if time_basis is not None and row_basis != time_basis:
                    raise ValueError('Use the same time reference for every verified physiology window.')
                time_basis = row_basis
                start, end = float(row['window_start_s']), float(row['window_end_s'])
                if start < 0 or start % WINDOW_SECONDS or end != start + WINDOW_SECONDS:
                    raise ValueError(f'{path.name} contains an invalid window for {participant}/{task}.')
                if start >= TASK_SECONDS:
                    continue  # Discard the extra trailing window some AVI files emit.
                key = participant, task, int(start)
                if key in seen:
                    raise ValueError(f'Duplicate verified aligned window {key}.')
                seen.add(key)
                if row['bvp_quality'] == row['eda_quality'] == 'ok':
                    values = tuple(float(row[col]) for col in PHYSIOLOGY_COLUMNS)
                    if not all(math.isfinite(value) for value in values):
                        raise ValueError(f'Non-finite accepted physiology features for {key}.')
                    windows[participant].append((task, int(start), values))
    if time_basis is None:
        raise ValueError('No verified windows were found in the alignment inputs.')
    return windows, time_basis


def xy(windows, participants):
    rows = [row for participant in participants for row in windows[participant]]
    return np.asarray([row[2] for row in rows]), np.asarray([TASK_LABELS[row[0]] for row in rows])


def forest(params):
    return RandomForestClassifier(**params, class_weight='balanced', random_state=SEED, n_jobs=1)


def choose_params(windows, inner_folds):
    inner_data = [(xy(windows, fold['train_participants']),
                   [xy(windows, [person]) for person in fold['validation_participants']])
                  for fold in inner_folds]
    scores = []
    for params in GRID:
        participant_scores = []
        for (x_train, y_train), validation in inner_data:
            model = forest(params).fit(x_train, y_train)
            for x_val, y_val in validation:
                participant_scores.append(f1_score(y_val, model.predict(x_val), labels=LABELS,
                                                   average='macro', zero_division=0))
        scores.append({'params': params, 'mean_participant_macro_f1': mean(participant_scores)})
    return max(scores, key=lambda score: score['mean_participant_macro_f1'])['params'], scores


def scores(y_true, predicted):
    precision, recall, _, support = precision_recall_fscore_support(y_true, predicted, labels=LABELS, zero_division=0)
    return {
        'macro_f1': f1_score(y_true, predicted, labels=LABELS, average='macro', zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_true, predicted),
        'accuracy': accuracy_score(y_true, predicted),
        'precision': precision.tolist(), 'recall': recall.tolist(), 'support': support.tolist(),
        'confusion_matrix': confusion_matrix(y_true, predicted, labels=LABELS).tolist(),
    }


def aggregated(per_person):
    return {
        'mean_participant_macro_f1': mean(row['macro_f1'] for row in per_person),
        'mean_participant_balanced_accuracy': mean(row['balanced_accuracy'] for row in per_person),
        'mean_participant_accuracy': mean(row['accuracy'] for row in per_person),
        'mean_participant_precision': [mean(row['precision'][idx] for row in per_person) for idx in LABELS],
        'mean_participant_recall': [mean(row['recall'][idx] for row in per_person) for idx in LABELS],
        'pooled_confusion_matrix': np.sum([row['confusion_matrix'] for row in per_person], axis=0).tolist(),
    }


def evaluate(windows, outer_folds):
    details = []
    for fold in outer_folds:
        test = fold['test_participant']
        x_train, y_train = xy(windows, fold['train_participants'])
        x_test, y_test = xy(windows, [test])
        params, grid_scores = choose_params(windows, fold['inner_folds'])
        predicted = forest(params).fit(x_train, y_train).predict(x_test)
        majority = DummyClassifier(strategy='most_frequent').fit(x_train, y_train).predict(x_test)
        details.append({
            'test_participant': test, 'selected_params': params, 'inner_grid': grid_scores,
            'random_forest': scores(y_test, predicted), 'majority': scores(y_test, majority),
            'predictions': [dict(task=row[0], window_start_s=row[1], target=int(target),
                                 random_forest=int(guess), majority=int(reference))
                            for row, target, guess, reference in zip(windows[test], y_test, predicted, majority, strict=True)],
        })
    return {'summary': {model: aggregated([row[model] for row in details])
                        for model in ('random_forest', 'majority')}, 'outer_folds': details}


def input_hash(path):
    with path.open('rb') as file:
        return {'filename': path.name, 'sha256': file_digest(file, 'sha256').hexdigest()}


def load_baseline_inputs(features_dir, baseline_path):
    baseline = json.loads(baseline_path.read_text(encoding='utf-8-sig'))
    software = {'python': platform.python_version(), 'numpy': np.__version__, 'scikit_learn': sklearn.__version__}
    if baseline['software'] != software:
        raise ValueError('Use the baseline Python, NumPy and scikit-learn versions.')
    settings = baseline['model_settings']
    if (baseline['labels'] != TASK_LABELS or settings['seed'] != SEED or settings['class_weight'] != 'balanced'
            or settings['inner_folds'] != INNER_FOLD_COUNT or settings['search_grid'] != GRID):
        raise ValueError('The saved baseline uses different labels or random forest settings.')
    paths = {modality: features_dir / f'{modality}_features.csv' for modality in FEATURE_COLUMNS}
    if {modality: input_hash(path) for modality, path in paths.items()} != baseline['inputs']:
        raise ValueError('The feature tables do not match the inputs used to train the saved baseline.')
    plan = make_plan(features_dir)
    if json.loads(json.dumps(plan)) != baseline['split_manifest']:
        raise ValueError('The regenerated split plan differs from the baseline split plan.')
    for modality, columns in FEATURE_COLUMNS.items():
        if baseline['results'][modality]['predictor_columns'] != list(columns):
            raise ValueError(f'The predictor order differs from the saved {modality} model.')
    return baseline, paths, plan


def audit_coverage(windows, participants):
    counts = {}
    nominal = Counter(label for label in TASK_LABELS.values() for _ in range(TASK_SECONDS // WINDOW_SECONDS))
    for participant in sorted(participants, key=participant_order):
        actual = Counter(TASK_LABELS[row[0]] for row in windows.get(participant, []))
        counts[participant] = {
            'nominal_by_class': [nominal[label] for label in LABELS],
            'usable_by_class': [actual[label] for label in LABELS],
            'accepted_window_coverage': sum(actual.values()) / sum(nominal.values()),
        }
    return counts


def run(features_dir, submitted_plan, aligned_paths):
    input_paths = {name: features_dir / f'{name}_features.csv' for name in FEATURE_COLUMNS}
    plan = make_plan(features_dir)
    if json.loads(json.dumps(plan)) != submitted_plan:
        raise ValueError('The split manifest differs from the regenerated plan. Rebuild it from these feature tables.')
    participants = plan['eligible_participants']
    known = set(participants) | set(plan['excluded_participants'])
    if len(participants) <= INNER_FOLD_COUNT:
        raise ValueError(f'Need at least {INNER_FOLD_COUNT + 1} eligible participants for nested validation; found '
                         f'{len(participants)}. No models were fitted.')
    datasets = {name: (columns, native_windows(input_paths[name], columns))
                for name, columns in FEATURE_COLUMNS.items()}
    verified_time_basis = None
    if aligned_paths:
        physiology, verified_time_basis = physiology_windows(aligned_paths, known)
        missing = [person for person in participants
                   if {TASK_LABELS[row[0]] for row in physiology.get(person, [])} != set(LABELS)]
        if missing:
            raise ValueError(f'Verified physiology windows from both task conditions are required for: {", ".join(missing)}.')
        datasets['physiology'] = PHYSIOLOGY_COLUMNS, physiology
    results = {}
    for name, (columns, data) in datasets.items():
        print(f'Evaluating {name} with {len(participants)} outer folds.', flush=True)
        results[name] = {'predictor_columns': columns, 'coverage': audit_coverage(data, known)} | evaluate(
            data, plan['outer_loso'],
        )
    return {
        'labels': TASK_LABELS, 'metric_label_order': LABELS,
        'model_settings': {'seed': SEED, 'class_weight': 'balanced', 'search_grid': GRID,
                           'inner_folds': INNER_FOLD_COUNT, 'selection_metric': 'mean_participant_macro_f1',
                           'selection_tie_break': 'first_in_grid_order'},
        'software': {'python': platform.python_version(), 'numpy': np.__version__, 'scikit_learn': sklearn.__version__},
        'inputs': {name: input_hash(path) for name, path in input_paths.items()},
        'verified_physiology_inputs': [input_hash(path) for path in aligned_paths],
        'verified_physiology_time_basis': verified_time_basis,
        'split_manifest': submitted_plan,
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--split-plan', type=Path, required=True)
    parser.add_argument('--verified-aligned', type=Path, action='append', default=[],
                        help='Add a verified alignment CSV from the physiology audit or video alignment tool. Repeat as needed.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('--output must be a new .json path.')
    try:
        result = run(args.features_dir, json.loads(args.split_plan.read_text(encoding='utf-8-sig')),
                     args.verified_aligned)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write('\n')
    except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f"Evaluated {', '.join(result['results'])} and wrote {args.output}.")


if __name__ == '__main__':
    main()
