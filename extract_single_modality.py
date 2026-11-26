"""Export independent UBFC-Phys visual, BVP or EDA feature tables."""

import argparse
import csv
from collections.abc import Iterator
from hashlib import file_digest
from pathlib import Path

from align_features import BVP_HZ, EDA_HZ, bvp_features, eda_features, read_signal, read_visual
from build_dataset_manifest import find_participants


WINDOW_SECONDS = 60
TASK_SECONDS = 180
TASK_LABELS = {'T1': 0, 'T2': 1, 'T3': 1}
FEATURE_COLUMNS = {
    'visual': ('eye_opening_median', 'mouth_opening_median', 'landmark_motion_median_per_s'),
    'bvp': ('bvp_pulse_rate_bpm', 'bvp_interval_median_ms', 'bvp_rmssd_ms'),
    'eda': ('eda_median', 'eda_iqr'),
}


def base_row(task_row: dict, start: int, stop: int, modality: str) -> dict:
    return dict(participant=task_row['participant'], task=task_row['task'],
                task_condition_label=TASK_LABELS[task_row['task']], modality=modality,
                native_window_start_s=start, native_window_end_s=stop,
                questionnaire_status=task_row['questionnaire_status'])


def signal_rows(task_row: dict, folder: Path, modality: str) -> Iterator[dict]:
    if task_row[f'{modality}_status'] != 'read_ok':
        raise ValueError(f"{task_row['participant']}/{task_row['task']} {modality} failed the inventory.")
    filename = task_row[f'{modality}_file']
    path = folder / filename
    with path.open('rb') as file:
        digest = file_digest(file, 'sha256').hexdigest()
    if digest != task_row[f'{modality}_sha256']:
        raise ValueError(f'{filename} has changed since inventory.')
    values = read_signal(path)
    rate, calculate = (BVP_HZ, bvp_features) if modality == 'bvp' else (EDA_HZ, eda_features)
    for start in range(0, TASK_SECONDS, WINDOW_SECONDS):
        stop = start + WINDOW_SECONDS
        result = calculate(values[start * rate:stop * rate], WINDOW_SECONDS * rate)
        quality = result.pop(f'{modality}_quality')
        yield base_row(task_row, start, stop, modality) | dict(
            source_file=filename, source_sha256=digest, quality_status=quality,
        ) | result


def visual_rows(task_row: dict, visual_dir: Path) -> Iterator[dict]:
    participant, task = task_row['participant'], task_row['task']
    path = visual_dir / f'{participant}_{task}_visual.csv'
    observed = read_visual(path, participant, task)
    windows = {(float(row['window_start_s']), float(row['window_end_s'])): row for row in observed}
    if len(windows) != len(observed):
        raise ValueError(f'{path.name} contains duplicate windows.')
    if any(start < 0 or start % WINDOW_SECONDS or stop != start + WINDOW_SECONDS for start, stop in windows):
        raise ValueError(f'{path.name} has windows outside the expected {WINDOW_SECONDS}-second grid.')
    columns = ('mediapipe_version', 'model_sha256', 'decoded_frames', 'face_frames', 'face_coverage',
               'geometry_frames', 'motion_pairs', *FEATURE_COLUMNS['visual'])
    for start in range(0, TASK_SECONDS, WINDOW_SECONDS):
        stop = start + WINDOW_SECONDS
        row = windows.get((start, stop))
        detail = {key: row[key] for key in columns} if row else dict.fromkeys(columns)
        quality = row['quality_status'] if row else 'missing_visual_window'
        yield base_row(task_row, start, stop, 'visual') | dict(
            source_file=task_row['video_file'], quality_status=quality,
        ) | detail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, action='append', required=True,
                        help='Directory containing participant folders. Repeat for multiple batches.')
    parser.add_argument('--modality', choices=FEATURE_COLUMNS, required=True)
    parser.add_argument('--visual-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.modality == 'visual' and args.visual_dir is None:
        parser.error('--visual-dir is required for visual exports.')
    if args.output.suffix.lower() != '.csv' or args.output.exists():
        parser.error('--output must be a new .csv path.')
    try:
        with args.manifest.open(encoding='utf-8-sig', newline='') as file:
            manifest = list(csv.DictReader(file))
        if not manifest:
            raise ValueError('The task manifest is empty.')
        if len({(task['participant'], task['task']) for task in manifest}) != len(manifest):
            raise ValueError('The task manifest contains duplicate task entries.')
        folders = find_participants(args.root) if args.modality != 'visual' else {}
        if folders:
            missing = {task['participant'] for task in manifest} - folders.keys()
            if missing:
                raise ValueError(f"Missing participant folders: {', '.join(sorted(missing))}.")
        rows = []
        for task in manifest:
            rows.extend(visual_rows(task, args.visual_dir) if args.modality == 'visual'
                        else signal_rows(task, folders[task['participant']], args.modality))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')
    accepted = sum(row['quality_status'] == 'ok' for row in rows)
    print(f'Wrote {len(rows)} {args.modality} windows ({accepted} pass feature checks) to {args.output}')


if __name__ == '__main__':
    main()
