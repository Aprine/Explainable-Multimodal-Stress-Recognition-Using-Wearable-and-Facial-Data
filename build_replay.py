"""Build a self-contained browser replay from verified held-out experiment results."""

import argparse
import csv
import json
import math
from pathlib import Path

from export_replay_models import FORMAT, SCORE_TOLERANCE, VERSION
from extract_single_modality import FEATURE_COLUMNS, TASK_LABELS, TASK_SECONDS, WINDOW_SECONDS
from train_random_forest import LABELS, input_hash, load_baseline_inputs, native_windows


TEMPLATE = Path(__file__).with_name('replay')


def prediction_index(folds):
    indexed = {}
    for fold in folds:
        participant = fold['test_participant']
        for item in fold['predictions']:
            key = participant, item['task'], item['window_start_s']
            if key in indexed:
                raise ValueError(f'Duplicate held-out prediction for {key}.')
            indexed[key] = (item['target'], item['random_forest'])
    return indexed


def explanation_index(folds, predictions, columns):
    expected = predictions.copy()
    indexed = {}
    for fold in folds:
        participant = fold['test_participant']
        base = fold['base_task_score']
        if not 0 <= base <= 1:
            raise ValueError(f'Invalid SHAP reference score for {participant}.')
        for item in fold['windows']:
            key = participant, item['task'], item['window_start_s']
            if expected.pop(key, None) != (item['target'], item['prediction']):
                raise ValueError(f'The explanation does not match the held-out prediction for {key}.')
            signed = item['signed_shap']
            score = item['task_score']
            if set(signed) != set(columns) or not 0 <= score <= 1 or not math.isclose(
                    base + sum(signed.values()), score, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f'Invalid saved SHAP contributions for {key}.')
            indexed[key] = {'prediction': item['prediction'], 'taskScore': score, 'referenceScore': base, 'shap': signed}
    if expected:
        raise ValueError('Replay explanations are missing for some held-out predictions.')
    return indexed


def replay_windows(path, participants, explanations, columns=None):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = {(row['participant'], row['task'], int(row['native_window_start_s'])): row['quality_status']
                for row in csv.DictReader(file) if row['participant'] in participants}
    vectors = native_windows(path, columns) if columns is not None else {}
    windows = {}
    unused = explanations.copy()
    for participant in participants:
        session = []
        features = {(task, start): values for task, start, values in vectors.get(participant, ())}
        for task, target in TASK_LABELS.items():
            for start in range(0, TASK_SECONDS, WINDOW_SECONDS):
                key = participant, task, start
                quality = rows.get(key, 'missing_window')
                explanation = unused.pop(key, None)
                if (quality == 'ok') != (explanation is not None):
                    raise ValueError(f'Saved prediction and quality disagree for {key}.')
                window = {'task': task, 'target': target, 'start': start, 'end': start + WINDOW_SECONDS,
                          'quality': quality, 'explanation': explanation}
                if columns is not None and quality == 'ok':
                    window['features'] = features[task, start]
                session.append(window)
        windows[participant] = session
    if unused:
        raise ValueError('Some held-out explanations could not be matched to a replay window.')
    return windows


def load_package(path, baseline_path, baseline, plan):
    package = json.loads(path.read_text(encoding='utf-8-sig'))
    if (package['format'] != FORMAT or package['version'] != VERSION or package['class_order'] != list(LABELS)
            or package['absolute_score_tolerance'] != SCORE_TOLERANCE or package['input_dtype'] != 'float32'
            or package['fitted_preprocessing'] is not None or package['task_labels'] != TASK_LABELS):
        raise ValueError('The model package uses an unsupported format or prediction contract.')
    if package['baseline'] != input_hash(baseline_path) or package['inputs'] != baseline['inputs']:
        raise ValueError('The model package must refer to the exact baseline and feature tables.')
    if set(package['modalities']) != set(FEATURE_COLUMNS):
        raise ValueError('The model package has an unexpected set of input streams.')
    for modality, columns in FEATURE_COLUMNS.items():
        stream = package['modalities'][modality]
        if ([feature['name'] for feature in stream['features']] != list(columns)
                or set(stream['models']) != set(plan['eligible_participants'])):
            raise ValueError(f'The model package does not match the features or participants for {modality}.')
        for fold, saved in zip(plan['outer_loso'], baseline['results'][modality]['outer_folds'], strict=True):
            participant = fold['test_participant']
            model = stream['models'][participant]
            if (model['test_participant'] != participant or model['train_participants'] != fold['train_participants']
                    or model['parameters'] != saved['selected_params']
                    or len(model['trees']) != saved['selected_params']['n_estimators']):
                raise ValueError(f'The model package does not match the saved fold for {modality}/{participant}.')
    return package


def build_data(features_dir, baseline_path, shap_path, model_package_path=None):
    baseline, paths, plan = load_baseline_inputs(features_dir, baseline_path)
    explanation = json.loads(shap_path.read_text(encoding='utf-8-sig'))
    if explanation['baseline'] != input_hash(baseline_path) or explanation['inputs'] != baseline['inputs']:
        raise ValueError('The explanation file must refer to the exact baseline and feature tables.')
    if explanation['explained_output'] != 'forest_predict_proba_task_class_1':
        raise ValueError('Replay requires explanations of the task-class random forest score.')
    package = load_package(model_package_path, baseline_path, baseline, plan) if model_package_path else None
    participants = plan['eligible_participants']
    modalities = {}
    for modality, path in paths.items():
        predictions = prediction_index(baseline['results'][modality]['outer_folds'])
        explanations = explanation_index(explanation['results'][modality]['outer_folds'], predictions,
                                         FEATURE_COLUMNS[modality])
        modalities[modality] = replay_windows(path, participants, explanations,
                                              FEATURE_COLUMNS[modality] if package else None)
    data = {'version': 1, 'participants': participants, 'modalities': modalities,
            'baseline': input_hash(baseline_path), 'attributions': input_hash(shap_path)}
    if package:
        data['modelPackage'] = package
        data['modelPackageSource'] = input_hash(model_package_path)
    return data


def render(data):
    source = (TEMPLATE / 'index.html').read_text(encoding='utf-8').split('<!-- inline:style -->')
    if len(source) != 2:
        raise ValueError('Replay template requires one stylesheet placeholder.')
    style = (TEMPLATE / 'replay.css').read_text(encoding='utf-8')
    head, tail = source
    body, scripts = tail.split('<!-- inline:data -->')
    javascript, end = scripts.split('<!-- inline:script -->')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    app = (TEMPLATE / 'replay.js').read_text(encoding='utf-8')
    if 'modelPackage' in data:
        forest = (TEMPLATE / 'forest.js').read_text(encoding='utf-8')
        benchmark = (TEMPLATE / 'benchmark.js').read_text(encoding='utf-8')
        app = f'{forest}\n{benchmark}\n{app}'
    return (head + f'<style>\n{style}</style>' + body
            + f'<script type="application/json" id="replay-data">{payload}</script>' + javascript
            + f'<script>\n{app}</script>' + end)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--shap', type=Path, required=True)
    parser.add_argument('--model-package', type=Path, help='Add browser inference from a portable forest package.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.html' or args.output.exists():
        parser.error('--output must be a new .html path.')
    try:
        data = build_data(args.features_dir, args.baseline, args.shap, args.model_package)
        html = render(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            file.write(html)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f"Wrote {args.output} with {len(data['participants'])} participants.")


if __name__ == '__main__':
    main()
