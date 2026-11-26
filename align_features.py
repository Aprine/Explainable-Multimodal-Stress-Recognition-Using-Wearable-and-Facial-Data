"""Join visual, BVP and EDA features on task-relative video windows."""

import argparse
import csv
import re
from dataclasses import asdict
from fractions import Fraction
from math import ceil, isfinite
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from visual_features import aggregate_windows, demo_observations


BVP_HZ = 64
EDA_HZ = 4
BVP_PROMINENCE = 0.20
MISSING_VALUES = {'', 'na', 'n/a', 'nan'}
VISUAL_FEATURES = ('eye_opening_median', 'mouth_opening_median', 'landmark_motion_median_per_s')


def read_signal(path: Path) -> np.ndarray:
    values = []
    with path.open(encoding='utf-8-sig', newline='') as file:
        for number, row in enumerate(csv.reader(file), start=1):
            if len(row) > 1:
                raise ValueError(f'{path.name}:{number}: expected a single column.')
            label = row[0].strip() if row else ''
            try:
                values.append(np.nan if label.lower() in MISSING_VALUES else float(label))
            except ValueError as error:
                raise ValueError(f'{path.name}:{number}: expected a number or missing value.') from error
    if not values:
        raise ValueError(f'{path.name} has no samples.')
    return np.asarray(values, dtype=float)


def sample_window(samples: np.ndarray, rate: int, start: int, end: int, offset: Fraction) -> np.ndarray:
    # The first signal sample occurs at `offset` on the reference timeline.
    left = ceil((start - offset) * rate)
    right = ceil((end - offset) * rate)
    return samples[max(0, left):max(0, right)]


def longest_finite_run(samples: np.ndarray) -> np.ndarray:
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(samples), False]))
    if not edges.size:
        return samples[:0]
    starts, ends = edges[::2], edges[1::2]
    index = int(np.argmax(ends - starts))
    return samples[starts[index]:ends[index]]


def bvp_filter_sos() -> np.ndarray:
    return butter(2, (0.5, 5.0), btype='bandpass', fs=BVP_HZ, output='sos')


def filter_bvp(run: np.ndarray) -> np.ndarray:
    return sosfiltfilt(bvp_filter_sos(), run - np.median(run))


def detect_bvp_peaks(filtered: np.ndarray, prominence: float = BVP_PROMINENCE) -> np.ndarray:
    low, high = np.quantile(filtered, [0.05, 0.95])
    peaks, _ = find_peaks(filtered, distance=ceil(0.30 * BVP_HZ), prominence=prominence * (high - low))
    return peaks


def bvp_peak_metrics(peaks: np.ndarray) -> dict:
    intervals = np.diff(peaks) / BVP_HZ
    valid = (intervals >= 0.30) & (intervals <= 2.0)
    successive = np.diff(intervals)[valid[:-1] & valid[1:]]
    row = dict(bvp_peak_count=int(peaks.size), bvp_interval_count=int(valid.sum()),
               bvp_pulse_rate_bpm=None, bvp_interval_median_ms=None, bvp_rmssd_ms=None)
    if valid.sum() < 3 or successive.size < 2:
        return row
    usable = intervals[valid]
    return row | dict(bvp_pulse_rate_bpm=float(60 / usable.mean()),
                      bvp_interval_median_ms=float(1000 * np.median(usable)),
                      bvp_rmssd_ms=float(1000 * np.sqrt(np.mean(successive**2))))


def bvp_features(samples: np.ndarray, expected: int) -> dict:
    finite_count = int(np.count_nonzero(np.isfinite(samples)))
    run = longest_finite_run(samples)
    row = dict(bvp_expected_samples=expected, bvp_finite_samples=finite_count,
               bvp_coverage=finite_count / expected, bvp_contiguous_samples=len(run),
               bvp_quality='low_coverage', bvp_peak_count=None, bvp_interval_count=None,
               bvp_pulse_rate_bpm=None, bvp_interval_median_ms=None, bvp_rmssd_ms=None)
    if finite_count * 100 < expected * 95:
        return row
    # Use one uninterrupted segment. Do not interpolate gaps or form intervals across them.
    if len(run) * 5 < expected * 4:
        return row | {'bvp_quality': 'fragmented'}
    if np.ptp(run) == 0:
        return row | {'bvp_quality': 'flat_signal'}
    metrics = bvp_peak_metrics(detect_bvp_peaks(filter_bvp(run)))
    quality = 'ok' if metrics['bvp_rmssd_ms'] is not None else 'insufficient_pulse_intervals'
    return row | metrics | {'bvp_quality': quality}


def eda_features(samples: np.ndarray, expected: int) -> dict:
    finite = samples[np.isfinite(samples)]
    row = dict(eda_expected_samples=expected, eda_finite_samples=int(finite.size),
               eda_coverage=finite.size / expected, eda_quality='low_coverage',
               eda_median=None, eda_iqr=None)
    if finite.size * 100 < expected * 95:
        return row
    low, high = np.quantile(finite, [0.25, 0.75])
    return row | dict(eda_quality='ok', eda_median=float(np.median(finite)), eda_iqr=float(high - low))


def read_visual(path: Path, participant: str, task: str) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        required = {'source', 'participant', 'task', 'window_start_s', 'window_end_s',
                    'quality_status', *VISUAL_FEATURES}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError('Visual CSV is missing required columns.')
        rows = list(reader)
    if not rows or any((row['source'], row['participant'], row['task']) != ('video', participant, task) for row in rows):
        raise ValueError('Visual CSV must contain only video windows for the specified participant and task.')
    return rows


def align(visual: list[dict], bvp: np.ndarray, eda: np.ndarray,
          bvp_offset: Fraction, eda_offset: Fraction, status: str, note: str) -> list[dict]:
    if not visual:
        raise ValueError('The visual export contains no windows.')
    joined = []
    width = Fraction(str(visual[0]['window_end_s'])) - Fraction(str(visual[0]['window_start_s']))
    if width not in (30, 60, 90):
        raise ValueError('Expected 30, 60 or 90 second windows.')
    for index, original in enumerate(visual):
        start = index * int(width)
        end = start + int(width)
        if (Fraction(str(original['window_start_s'])), Fraction(str(original['window_end_s']))) != (start, end):
            raise ValueError('Visual windows must be consecutive, ordered, and start at 0.')
        face_ok = original['quality_status'] == 'ok'
        if face_ok and any(not isfinite(float(original[key])) for key in VISUAL_FEATURES):
            raise ValueError('An accepted visual window lacks finite features.')
        bvp_row = bvp_features(sample_window(bvp, BVP_HZ, start, end, bvp_offset), (end - start) * BVP_HZ)
        eda_row = eda_features(sample_window(eda, EDA_HZ, start, end, eda_offset), (end - start) * EDA_HZ)
        quality_pass = face_ok and bvp_row['bvp_quality'] == eda_row['eda_quality'] == 'ok'
        if not quality_pass:
            combined = 'rejected'
        elif status == 'verified' and original['source'] == 'video':
            combined = 'eligible'
        else:
            combined = 'candidate'
        row = original.copy()
        row['visual_quality'] = row.pop('quality_status')
        joined.append(row | bvp_row | eda_row | dict(
            bvp_offset_s=float(bvp_offset), eda_offset_s=float(eda_offset), alignment_status=status,
            alignment_note=note, fusion_status=combined,
        ))
    return joined


def synthetic_example() -> list[dict]:
    visual = [dict(source='synthetic', participant='demo', task='T1', mediapipe_version='', model_sha256='')
              | asdict(row) for row in aggregate_windows(demo_observations(), 60)]
    bvp = np.sin(2 * np.pi * 1.2 * np.arange(120 * BVP_HZ) / BVP_HZ)
    eda = np.linspace(1.0, 2.0, 120 * EDA_HZ)
    eda[-16:] = np.nan
    return align(visual, bvp, eda, Fraction(1, 2), Fraction(0), 'synthetic', 'Known synthetic offsets')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    demo = modes.add_parser('demo', help='Run the synthetic integration example.')
    demo.add_argument('--output', type=Path, required=True)
    ubfc = modes.add_parser('ubfc', help='Join one UBFC-Phys task with a previously extracted visual CSV.')
    ubfc.add_argument('--folder', type=Path, required=True)
    ubfc.add_argument('--visual', type=Path, required=True)
    ubfc.add_argument('--participant', required=True)
    ubfc.add_argument('--task', choices=('T1', 'T2', 'T3'), required=True)
    ubfc.add_argument('--bvp-offset-s', type=Fraction, required=True)
    ubfc.add_argument('--eda-offset-s', type=Fraction, required=True)
    ubfc.add_argument('--alignment', choices=('provisional', 'verified'), required=True)
    ubfc.add_argument('--note', required=True, help='Record the timing evidence or assumption.')
    ubfc.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.csv' or args.output.exists():
        parser.error('--output must be a new .csv path.')
    try:
        if args.mode == 'demo':
            rows = synthetic_example()
        else:
            if re.fullmatch(r's(?:[1-9]|[1-4]\d|5[0-6])', args.participant) is None or not args.note.strip():
                raise ValueError('Use a valid UBFC-Phys participant ID and a non-empty alignment note.')
            suffix = f'{args.participant}_{args.task}.csv'
            rows = align(read_visual(args.visual, args.participant, args.task),
                         read_signal(args.folder / f'bvp_{suffix}'), read_signal(args.folder / f'eda_{suffix}'),
                         args.bvp_offset_s, args.eda_offset_s, args.alignment, args.note.strip())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {len(rows)} windows to {args.output}')


if __name__ == '__main__':
    main()
