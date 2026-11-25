"""Build a common participant-level split plan for independent feature tables."""

import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from extract_single_modality import FEATURE_COLUMNS, TASK_LABELS, TASK_SECONDS, WINDOW_SECONDS


SEED = 42
INNER_FOLD_COUNT = 5
IDENTITY_REVIEW_STATUS = {'duplicate_with_unexpected_name'}


def participant_order(participant: str) -> int:
    return int(participant[1:])


def read_table(path: Path, modality: str):
    counts = defaultdict(Counter)
    questionnaire_status = {}
    seen = set()
    required = {'participant', 'task', 'task_condition_label', 'modality', 'quality_status',
                'questionnaire_status', 'native_window_start_s', 'native_window_end_s',
                *FEATURE_COLUMNS[modality]}
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{path.name} is missing feature or metadata columns.')
        for number, row in enumerate(reader, start=2):
            participant, task = row['participant'], row['task']
            if not re.fullmatch(r's[1-9][0-9]*', participant) or task not in TASK_LABELS:
                raise ValueError(f'{path.name}:{number} has an invalid participant or task.')
            label = TASK_LABELS[task]
            if row['modality'] != modality or row['task_condition_label'] != str(label):
                raise ValueError(f'{path.name}:{number} has an unexpected modality or task label.')
            start, end = int(row['native_window_start_s']), int(row['native_window_end_s'])
            key = participant, task, start
            if (start not in range(0, TASK_SECONDS, WINDOW_SECONDS) or end != start + WINDOW_SECONDS
                    or key in seen):
                raise ValueError(f'{path.name}:{number} has an invalid or duplicate window.')
            seen.add(key)
            status = row['questionnaire_status']
            if questionnaire_status.setdefault(participant, status) != status:
                raise ValueError(f'{path.name}:{number} has conflicting questionnaire status.')
            counts[participant]['total_windows'] += 1
            if row['quality_status'] == 'ok':
                if not all(math.isfinite(float(row[column])) for column in FEATURE_COLUMNS[modality]):
                    raise ValueError(f'{path.name}:{number} has non-finite accepted features.')
                counts[participant][f'label_{label}_accepted'] += 1
            else:
                counts[participant]['rejected_windows'] += 1
    if not seen:
        raise ValueError(f'{path.name} is empty.')
    for totals in counts.values():
        for key in ('label_0_accepted', 'label_1_accepted', 'rejected_windows'):
            totals.setdefault(key, 0)
    return counts, questionnaire_status


def make_outer_folds(participants: list[str]) -> list[dict]:
    folds = []
    for test in participants:
        train = [participant for participant in participants if participant != test]
        if not train:
            break
        inner = []
        if len(train) >= INNER_FOLD_COUNT:
            shuffled = train.copy()
            random.Random(SEED).shuffle(shuffled)
            for index in range(INNER_FOLD_COUNT):
                validation = shuffled[index::INNER_FOLD_COUNT]
                inner.append({'train_participants': [participant for participant in train if participant not in validation],
                              'validation_participants': sorted(validation, key=participant_order)})
        folds.append({'test_participant': test, 'train_participants': train, 'inner_folds': inner})
    return folds


def make_plan(features_dir: Path) -> dict:
    tables = {modality: read_table(features_dir / f'{modality}_features.csv', modality)
              for modality in FEATURE_COLUMNS}
    participants = sorted(set().union(*(counts.keys() for counts, _ in tables.values())), key=participant_order)
    eligible, excluded = [], {}
    for participant in participants:
        statuses = {status[participant] for _, status in tables.values() if participant in status}
        if len(statuses) != 1:
            raise ValueError(f'{participant} has conflicting questionnaire status across feature tables.')
        reasons = []
        if statuses & IDENTITY_REVIEW_STATUS:
            reasons.append('participant_identity_review_pending')
        for modality, (counts, _) in tables.items():
            counts_for_participant = counts.get(participant, {})
            if any(not counts_for_participant.get(f'label_{label}_accepted') for label in set(TASK_LABELS.values())):
                reasons.append(f'{modality}_missing_accepted_windows_for_one_or_more_classes')
        if reasons:
            excluded[participant] = reasons
        else:
            eligible.append(participant)
    folds = make_outer_folds(eligible)
    nested_ready = bool(folds) and all(fold['inner_folds'] for fold in folds)
    split_status = 'exploratory_only' if folds else 'no_outer_splits'
    if nested_ready:
        split_status = 'nested_split_available'
    return {
        'scope': 'single_modality_split_plan',
        'split_status': split_status,
        'window_time_basis': 'native_relative_per_modality',
        'target_column': 'task_condition_label',
        'task_to_label': TASK_LABELS,
        'predictor_columns': FEATURE_COLUMNS,
        'accepted_quality_status': 'ok',
        'inner_grouped_folds_required': INNER_FOLD_COUNT,
        'inner_split_seed': SEED,
        'nested_validation_status': 'available' if nested_ready else 'insufficient_participant_groups',
        'eligible_participants': eligible,
        'excluded_participants': excluded,
        'window_counts_by_modality_and_participant': {modality: counts for modality, (counts, _) in tables.items()},
        'outer_loso': folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('--output must be a new .json path.')
    try:
        plan = make_plan(args.features_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            json.dump(plan, file, indent=2)
            file.write('\n')
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f"Wrote {len(plan['outer_loso'])} outer splits to {args.output}. "
          f"Nested validation: {plan['nested_validation_status']}.")


if __name__ == '__main__':
    main()
