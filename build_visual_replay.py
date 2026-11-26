"""Build a local visual benchmark with the pinned MediaPipe browser runtime."""

import argparse
import base64
import csv
import json
import tarfile
from hashlib import file_digest
from pathlib import Path

from build_replay import TEMPLATE, build_data
from extract_single_modality import WINDOW_SECONDS
from train_random_forest import input_hash
from visual_features import MAX_MOTION_GAP_MS


RUNTIME_VERSION = '1.2.3'
RUNTIME_SHA512 = 'sxJyfhbN+EamexhaaCmUlw7v8vWWMum7VDsORe6d4c8Dk/xlI4qiIgoSw9cE9hpvYhVRRVLIA8y605FbqWkNeQ=='
RUNTIME_FILES = ('vision_bundle.mjs', 'wasm/vision_wasm_internal.js', 'wasm/vision_wasm_internal.wasm',
                 'wasm/vision_wasm_module_internal.js', 'wasm/vision_wasm_module_internal.wasm')


def build(args):
    replay = build_data(args.features_dir, args.baseline, args.shap, args.model_package)
    model_sha = input_hash(args.landmarker)['sha256']
    with (args.features_dir / 'visual_features.csv').open(encoding='utf-8-sig', newline='') as table:
        digests = {row['model_sha256'] for row in csv.DictReader(table) if row['quality_status'] == 'ok'}
    if digests != {model_sha}:
        raise ValueError('The landmark model does not match the visual feature table.')
    with args.runtime.open('rb') as file:
        if base64.b64encode(file_digest(file, 'sha512').digest()).decode() != RUNTIME_SHA512:
            raise ValueError('The MediaPipe runtime does not match the pinned npm package.')
    visual = replay['modelPackage']['modalities']['visual']
    config = {'windowSeconds': WINDOW_SECONDS, 'maxMotionGapMs': MAX_MOTION_GAP_MS, 'detectorModelSha256': model_sha,
              'runtimeVersion': RUNTIME_VERSION, 'stream': visual, 'reference': replay['modalities']['visual'],
              'modelPackage': replay['modelPackageSource'], 'baseline': replay['baseline']}
    template = (TEMPLATE / 'visual.html').read_text(encoding='utf-8')
    style = (TEMPLATE / 'replay.css').read_text(encoding='utf-8')
    data = json.dumps(config, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    script = '\n'.join((TEMPLATE / name).read_text(encoding='utf-8') for name in (
        'forest.js', 'visual_geometry.js', 'visual_benchmark.js',
    ))
    output = args.output_dir
    output.mkdir(parents=True)
    assets = output / 'assets'
    assets.mkdir()
    with tarfile.open(args.runtime, 'r:gz') as package:
        for name in RUNTIME_FILES:
            member = package.getmember(f'package/{name}')
            if not member.isfile():
                raise ValueError(f'Expected a regular runtime file for {name}.')
            with package.extractfile(member) as runtime:
                (assets / Path(name).name).write_bytes(runtime.read())
    (assets / 'face_landmarker.task').write_bytes(args.landmarker.read_bytes())
    html = (template.replace('<!-- inline:style -->', f'<style>{style}</style>', 1)
            .replace('<!-- inline:data -->', f'<script type="application/json" id="visual-data">{data}</script>', 1)
            .replace('<!-- inline:script -->', f'<script type="module">{script}</script>', 1))
    (output / 'index.html').write_text(html, encoding='utf-8', newline='\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('features-dir', 'baseline', 'shap', 'model-package', 'landmarker', 'runtime', 'output-dir'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args)
    except (OSError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote the visual benchmark to {args.output_dir}.')


if __name__ == '__main__':
    main()
