"""Extract per-task visual features for the selected UBFC-Phys manifest."""

import argparse
import csv
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
from pathlib import Path

from align_features import read_visual
from build_dataset_manifest import find_participants


def run_task(row, folder, model, digest, output, existing):
    participant, task = row['participant'], row['task']
    key = f'{participant}_{task}'
    video = folder / row['video_file']
    if row['video_status'] != 'header_ok' or video.stat().st_size != int(row['video_bytes']):
        raise ValueError('Video does not match the inventoried header status and file size.')
    target = output / f'{key}_visual.csv'
    source = existing.get((participant, task), target)
    if source.is_file():
        checked = read_visual(source, participant, task)
        if any(item['model_sha256'] != digest or float(item['window_end_s']) - float(item['window_start_s']) != 60
               for item in checked):
            raise ValueError('Existing visual CSV uses a different model or window duration.')
        if source.resolve() != target.resolve():
            with target.open('xb') as file:
                file.write(source.read_bytes())
        return 'reused'
    result = subprocess.run(
        [sys.executable, '-B', str(Path(__file__).with_name('visual_features.py')), 'video',
         '--input', str(video), '--model', str(model), '--participant', participant,
         '--task', task, '--output', str(target)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors='replace', check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else f'Exit code {result.returncode}')
    read_visual(target, participant, task)
    return 'extracted'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, action='append', required=True,
                        help='Directory containing participant folders. Repeat for multiple batches.')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reuse', action='append', type=Path, default=[])
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    with args.manifest.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        parser.error('The task manifest is empty.')
    keys = Counter((row['participant'], row['task']) for row in rows)
    duplicates = [f'{participant}/{task}' for (participant, task), count in keys.items() if count > 1]
    if duplicates:
        parser.error(f"Manifest has duplicate task entries: {', '.join(duplicates)}.")
    try:
        folders = find_participants(args.root)
        missing = {participant for participant, _ in keys} - folders.keys()
        if missing:
            raise ValueError(f"Missing participant folders: {', '.join(sorted(missing))}.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    with args.model.open('rb') as file:
        digest = file_digest(file, 'sha256').hexdigest()
    existing = {}
    for path in args.reuse:
        with path.open(encoding='utf-8-sig', newline='') as file:
            row = next(csv.DictReader(file))
        key = row['participant'], row['task']
        if key in existing:
            parser.error(f'Multiple reuse inputs for {key}.')
        existing[key] = path
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_task, row, folders[row['participant']], args.model, digest, args.output_dir, existing):
                f"{row['participant']}/{row['task']}" for row in rows}
        for index, job in enumerate(as_completed(jobs), start=1):
            try:
                detail = job.result()
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                failures += 1
                detail = f'failed ({error})'
            print(f'[{index}/{len(jobs)}] {jobs[job]} {detail}', flush=True)
    if failures:
        parser.exit(1, f'{failures} task(s) failed. Successful task CSVs are available for resuming.\n')


if __name__ == '__main__':
    main()
