"""Generate exact held-out SHAP attributions for the single-modality baselines."""

import argparse
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from extract_single_modality import FEATURE_COLUMNS
from train_random_forest import GRID, forest, input_hash, load_baseline_inputs, native_windows, xy


RANK_DECIMALS = 12
ADDITIVITY_ATOL = 1e-10


def exact_shapley(score, observations, background):
    """Enumerate all coalitions for the empirical background-replacement game."""
    feature_count = observations.shape[1]
    full_mask = (1 << feature_count) - 1
    base_value = float(np.mean(score(background)))
    output = score(observations)
    values = {0: np.full(len(observations), base_value), full_mask: output}
    for mask in range(1, full_mask):
        selected = [idx for idx in range(feature_count) if mask & (1 << idx)]
        copies = np.broadcast_to(background, (len(observations), *background.shape)).copy()
        copies[:, :, selected] = observations[:, None, selected]
        values[mask] = score(copies.reshape(-1, feature_count)).reshape(len(observations), len(background)).mean(axis=1)

    attributions = np.zeros_like(observations, dtype=float)
    for idx in range(feature_count):
        bit = 1 << idx
        for mask in range(full_mask):
            if not mask & bit:
                weight = 1 / (feature_count * comb(feature_count - 1, mask.bit_count()))
                attributions[:, idx] += weight * (values[mask | bit] - values[mask])
    return base_value, output, attributions


def feature_summary(columns, values):
    ranks = rankdata(-np.round(values, RANK_DECIMALS), method='average')
    return [
        {'feature': columns[idx], 'mean_abs_shap': float(values[idx]), 'rank': float(ranks[idx])}
        for idx in np.argsort(ranks, kind='stable')
    ]


def stability(columns, participant_means):
    thresholded = {participant: np.round(values, RANK_DECIMALS)
                   for participant, values in participant_means.items()}
    pairs = []
    for (first, x), (second, y) in combinations(thresholded.items(), 2):
        rho = float(spearmanr(x, y).statistic) if np.ptp(x) and np.ptp(y) else None
        pairs.append({'participants': [first, second], 'spearman_rho': rho})
    defined = [pair['spearman_rho'] for pair in pairs if pair['spearman_rho'] is not None]
    top_counts = {column: sum(bool(values[idx] == np.max(values)) for values in thresholded.values())
                  for idx, column in enumerate(columns)}
    return {
        'top_rank_participant_counts_including_ties': top_counts,
        'defined_pairwise_correlations': len(defined), 'total_participant_pairs': len(pairs),
        'mean_pairwise_spearman_rho': float(np.mean(defined)) if defined else None,
        'pairwise_rank_correlations': pairs,
    }


def explain_modality(path, columns, outer_folds, baseline_result):
    windows = native_windows(path, columns)
    records = baseline_result['outer_folds']
    by_person = {row['test_participant']: row for row in records}
    if len(records) != len(outer_folds) or by_person.keys() != {fold['test_participant'] for fold in outer_folds}:
        raise ValueError('The saved baseline does not have exactly one evaluation for each outer fold.')

    explanations, participant_means = [], {}
    for fold in outer_folds:
        person = fold['test_participant']
        saved = by_person[person]
        params = saved['selected_params']
        if params not in GRID or person in fold['train_participants']:
            raise ValueError(f'Invalid saved parameters or test participant overlap for {person}.')
        x_train, y_train = xy(windows, fold['train_participants'])
        x_test, y_test = xy(windows, [person])
        model = forest(params).fit(x_train, y_train)
        predicted = model.predict(x_test)
        expected = [(row['task'], row['window_start_s'], row['target'], row['random_forest'])
                    for row in saved['predictions']]
        reproduced = [(row[0], row[1], int(label), int(guess)) for row, label, guess in
                      zip(windows[person], y_test, predicted, strict=True)]
        if reproduced != expected:
            raise ValueError(f'Refitted predictions differ from the saved baseline for {path.name}/{person}.')
        task_class = model.classes_.tolist().index(1)

        def score(rows):
            return model.predict_proba(rows)[:, task_class]

        base_value, output, attributions = exact_shapley(score, x_test, x_train)
        error = float(np.max(np.abs(base_value + attributions.sum(axis=1) - output)))
        if not np.isfinite(attributions).all() or not np.isfinite(error) or error > ADDITIVITY_ATOL:
            raise ValueError(f'SHAP contributions failed the additivity check for {path.name}/{person}.')
        participant_means[person] = np.abs(attributions).mean(axis=0)
        explanations.append({
            'test_participant': person, 'reference_participants': fold['train_participants'],
            'reference_window_count': len(x_train), 'selected_params': params,
            'base_task_score': base_value, 'max_additivity_error': error,
            'feature_summary': feature_summary(columns, participant_means[person]),
            'windows': [
                {'task': task, 'window_start_s': start, 'target': label, 'prediction': guess,
                 'task_score': float(probability), 'signed_shap': dict(zip(columns, attribution.tolist(), strict=True))}
                for (task, start, label, guess), probability, attribution in
                zip(reproduced, output, attributions, strict=True)
            ],
        })
    return {
        'summary': feature_summary(columns, np.mean(list(participant_means.values()), axis=0)),
        'ranking_stability': stability(columns, participant_means),
        'outer_folds': explanations,
    }


def run(features_dir, baseline_path):
    baseline, paths, plan = load_baseline_inputs(features_dir, baseline_path)
    results = {}
    for modality, columns in FEATURE_COLUMNS.items():
        print(f'Explaining held-out {modality} predictions.', flush=True)
        results[modality] = explain_modality(paths[modality], columns, plan['outer_loso'], baseline['results'][modality])
    return {
        'method': 'exact_shapley_empirical_background_replacement',
        'explained_output': 'forest_predict_proba_task_class_1',
        'reference': 'all_accepted_outer_training_windows_only',
        'aggregation': 'mean_absolute_per_participant_then_equal_participant_mean',
        'ranking_decimals': RANK_DECIMALS, 'additivity_atol': ADDITIVITY_ATOL,
        'baseline': input_hash(baseline_path), 'inputs': baseline['inputs'], 'software': baseline['software'],
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('--output must be a new .json path.')
    try:
        result = run(args.features_dir, args.baseline)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write('\n')
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {args.output}.')


if __name__ == '__main__':
    main()
