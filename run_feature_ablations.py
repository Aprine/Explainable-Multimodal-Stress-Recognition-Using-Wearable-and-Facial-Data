"""Retrain the single-modality forests after removing one predictor at a time."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import numpy as np

from build_grouped_splits import SEED
from extract_single_modality import FEATURE_COLUMNS
from train_random_forest import evaluate, input_hash, load_baseline_inputs, native_windows


BOOTSTRAP_SAMPLES = 10_000


def compare_folds(full_folds, ablated_folds):
    full_by_person = {fold['test_participant']: fold for fold in full_folds}
    ablated_by_person = {fold['test_participant']: fold for fold in ablated_folds}
    if (len(full_by_person) != len(full_folds) or len(ablated_by_person) != len(ablated_folds)
            or full_by_person.keys() != ablated_by_person.keys()):
        raise ValueError('Ablation and saved baseline must have the same distinct test participants.')

    paired = []
    for full in full_folds:
        participant = full['test_participant']
        ablated = ablated_by_person[participant]
        full_windows = [(row['task'], row['window_start_s'], row['target']) for row in full['predictions']]
        ablated_windows = [(row['task'], row['window_start_s'], row['target']) for row in ablated['predictions']]
        if full_windows != ablated_windows:
            raise ValueError(f'Ablation and baseline predict different test windows for {participant}.')
        full_score = full['random_forest']['macro_f1']
        ablated_score = ablated['random_forest']['macro_f1']
        paired.append({'participant': participant, 'full_macro_f1': full_score, 'ablated_macro_f1': ablated_score,
                       'delta_macro_f1': ablated_score - full_score})
    return paired


def participant_resampling_interval(deltas):
    rng = np.random.default_rng(SEED)
    sample_indexes = rng.integers(0, len(deltas), size=(BOOTSTRAP_SAMPLES, len(deltas)))
    resampled_means = np.asarray(deltas)[sample_indexes].mean(axis=1)
    return np.quantile(resampled_means, [0.025, 0.975]).tolist()


def run_variant(path, retained, folds, full_folds):
    windows = native_windows(path, retained)
    evaluation = evaluate(windows, folds)
    paired = compare_folds(full_folds, evaluation['outer_folds'])
    differences = [row['delta_macro_f1'] for row in paired]
    return {
        'retained_predictors': retained,
        'mean_delta_macro_f1': mean(differences),
        'participant_resampling_interval_95': participant_resampling_interval(differences),
        'paired_participant_scores': paired,
    } | evaluation


def run(features_dir, baseline_path, workers):
    baseline, paths, plan = load_baseline_inputs(features_dir, baseline_path)
    results = {
        modality: {'full_macro_f1': baseline['results'][modality]['summary']['random_forest']['mean_participant_macro_f1'],
                   'drop_one': {}}
        for modality in FEATURE_COLUMNS
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for modality, columns in FEATURE_COLUMNS.items():
            full_folds = baseline['results'][modality]['outer_folds']
            for removed in columns:
                retained = tuple(name for name in columns if name != removed)
                future = pool.submit(run_variant, paths[modality], retained, plan['outer_loso'], full_folds)
                jobs[future] = modality, removed
        for future in as_completed(jobs):
            modality, removed = jobs[future]
            results[modality]['drop_one'][removed] = future.result()
            print(f'Finished {modality} without {removed}.', flush=True)

    for modality, result in results.items():
        result['drop_one'] = {feature: result['drop_one'][feature] for feature in FEATURE_COLUMNS[modality]}
    return {
        'method': 'drop_one_feature_refit_with_matched_nested_validation',
        'delta_definition': 'ablated_macro_f1_minus_full_macro_f1',
        'interval_method': 'descriptive_percentile_resampling_of_paired_participant_deltas',
        'bootstrap_samples': BOOTSTRAP_SAMPLES, 'bootstrap_seed': SEED,
        'baseline': input_hash(baseline_path), 'inputs': baseline['inputs'], 'software': baseline['software'],
        'model_settings': baseline['model_settings'], 'split_manifest': baseline['split_manifest'], 'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.json' or args.output.exists():
        parser.error('--output must be a new .json path.')
    try:
        result = run(args.features_dir, args.baseline, args.workers)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write('\n')
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {args.output}.')


if __name__ == '__main__':
    main()
