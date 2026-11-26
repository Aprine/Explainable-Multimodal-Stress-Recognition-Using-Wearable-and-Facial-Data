"""Build offline browser benchmarks for raw BVP and EDA processing."""

import argparse
import json
from pathlib import Path

from scipy.signal import sosfilt_zi

from align_features import BVP_HZ, BVP_PROMINENCE, EDA_HZ, bvp_filter_sos
from build_replay import TEMPLATE, build_data
from extract_single_modality import TASK_SECONDS, WINDOW_SECONDS


def build_physiology_data(features_dir, baseline, shap, package):
    replay = build_data(features_dir, baseline, shap, package)
    streams = ('bvp', 'eda')
    sos = bvp_filter_sos()
    return {
        'sampleRates': {'bvp': BVP_HZ, 'eda': EDA_HZ},
        'windowSeconds': WINDOW_SECONDS,
        'taskSeconds': TASK_SECONDS,
        'prominenceFactor': BVP_PROMINENCE,
        'bvpFilter': {'sos': sos.tolist(), 'zi': sosfilt_zi(sos).tolist(),
                      'padLength': 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum().item(),
                                                              (sos[:, 5] == 0).sum().item()))},
        'featureTolerance': 1e-8,
        'scoreTolerance': replay['modelPackage']['absolute_score_tolerance'],
        'baseline': replay['baseline'],
        'modelPackageSource': replay['modelPackageSource'],
        'streams': {name: replay['modelPackage']['modalities'][name] for name in streams},
        'reference': {
            name: {participant: [
                {'task': window['task'], 'start': window['start'], 'quality': window['quality'],
                 'features': window.get('features'),
                 'prediction': window['explanation']['prediction'] if window['explanation'] else None,
                 'taskScore': window['explanation']['taskScore'] if window['explanation'] else None}
                for window in windows
            ] for participant, windows in replay['modalities'][name].items()}
            for name in streams
        },
    }


def render(data):
    template = (TEMPLATE / 'physiology.html').read_text(encoding='utf-8')
    style = (TEMPLATE / 'replay.css').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    script = '\n'.join((TEMPLATE / name).read_text(encoding='utf-8') for name in (
        'forest.js', 'benchmark.js', 'physiology.js', 'physiology_benchmark.js',
    ))
    return (template.replace('<!-- inline:style -->', f'<style>{style}</style>', 1)
            .replace('<!-- inline:data -->', f'<script type="application/json" id="physiology-data">{payload}</script>', 1)
            .replace('<!-- inline:script -->', f'<script>{script}</script>', 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-dir', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--shap', type=Path, required=True)
    parser.add_argument('--model-package', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.html':
        parser.error('--output must be an .html path.')
    try:
        data = build_physiology_data(args.features_dir, args.baseline, args.shap, args.model_package)
        html = render(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            file.write(html)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {args.output}.')


if __name__ == '__main__':
    main()
