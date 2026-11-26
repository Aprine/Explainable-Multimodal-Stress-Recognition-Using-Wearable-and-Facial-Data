"""Export portable single-modality forests from the saved held-out experiment."""

import argparse
import json
import math
from pathlib import Path

from train_random_forest import GRID, LABELS, forest, input_hash, load_baseline_inputs, native_windows, xy
from extract_single_modality import FEATURE_COLUMNS
from visual_features import EYES, MOUTH, MOTION_POINTS


FORMAT = 'ubfc_random_forest'
VERSION = 1
SCORE_TOLERANCE = 1e-9
UNITS = {
    'eye_opening_median': 'ratio of eyelid separation to eye width',
    'mouth_opening_median': 'ratio of lip separation to mouth width',
    'landmark_motion_median_per_s': 'outer eye-corner distances per second',
    'bvp_pulse_rate_bpm': 'beats per minute',
    'bvp_interval_median_ms': 'milliseconds',
    'bvp_rmssd_ms': 'milliseconds',
    'eda_median': 'EDA source-file units',
    'eda_iqr': 'EDA source-file units',
}


def tree_nodes(tree):
    nodes = []
    for node, left in enumerate(tree.children_left):
        if left == -1:
            rest, task = map(float, tree.value[node, 0])
            total = rest + task
            if not math.isfinite(total) or min(rest, task) < 0 or total <= 0:
                raise ValueError('A tree leaf contains invalid class weights.')
            nodes.append([rest / total, task / total])
        else:
            nodes.append([int(tree.feature[node]), float(tree.threshold[node]),
                          int(left), int(tree.children_right[node])])
    return nodes


def build_package(features_dir, baseline_path):
    baseline, paths, plan = load_baseline_inputs(features_dir, baseline_path)
    modalities = {}
    for modality, columns in FEATURE_COLUMNS.items():
        windows = native_windows(paths[modality], columns)
        saved_folds = baseline['results'][modality]['outer_folds']
        models = {}
        for fold, saved in zip(plan['outer_loso'], saved_folds, strict=True):
            test = fold['test_participant']
            params = saved['selected_params']
            if saved['test_participant'] != test or params not in GRID:
                raise ValueError(f'Invalid saved fold or parameters for {modality}/{test}.')
            train = fold['train_participants']
            x_train, y_train = xy(windows, train)
            x_test, y_test = xy(windows, [test])
            model = forest(params).fit(x_train, y_train)
            if tuple(model.classes_) != LABELS:
                raise ValueError(f'Unexpected class order for {modality}/{test}.')
            reproduced = [(row[0], row[1], int(target), int(prediction))
                          for row, target, prediction in zip(windows[test], y_test, model.predict(x_test), strict=True)]
            expected = [(row['task'], row['window_start_s'], row['target'], row['random_forest'])
                        for row in saved['predictions']]
            if reproduced != expected:
                raise ValueError(f'Refitted predictions differ from the saved baseline for {modality}/{test}.')
            models[test] = {
                'id': f'ubfc-rf-v{VERSION}-{modality}-{test}',
                'train_participants': train,
                'test_participant': test,
                'parameters': params,
                'trees': [tree_nodes(tree.tree_) for tree in model.estimators_],
            }
        modalities[modality] = {
            'features': [{'name': name, 'unit': UNITS[name]} for name in columns],
            'models': models,
        }
    modalities['visual']['landmarks'] = {
        'eye_groups': EYES,
        'mouth_group': MOUTH,
        'motion_group': MOTION_POINTS,
        'motion_reference_eye_corners': [EYES[0][0], EYES[1][1]],
    }
    return {
        'format': FORMAT,
        'version': VERSION,
        'baseline': input_hash(baseline_path),
        'inputs': baseline['inputs'],
        'software': baseline['software'],
        'seed': baseline['model_settings']['seed'],
        'class_weight': baseline['model_settings']['class_weight'],
        'class_order': LABELS,
        'task_labels': baseline['labels'],
        'input_dtype': 'float32',
        'fitted_preprocessing': None,
        'absolute_score_tolerance': SCORE_TOLERANCE,
        'node_fields': {'decision': ['feature_index', 'threshold', 'left', 'right'],
                        'leaf': ['rest_probability', 'task_probability']},
        'modalities': modalities,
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
        package = build_package(args.features_dir, args.baseline)
        encoded = json.dumps(package, separators=(',', ':'), allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            file.write(encoded + '\n')
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    count = sum(len(item['models']) for item in package['modalities'].values())
    print(f'Wrote {args.output} with {count} held-out fold models.')


if __name__ == '__main__':
    main()
