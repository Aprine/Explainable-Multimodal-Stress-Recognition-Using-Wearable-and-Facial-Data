"""Inspect timing evidence and BVP peak sensitivity for one UBFC-Phys task."""

import argparse
import csv
import json
import re
from pathlib import Path

import av
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from align_features import (
    BVP_HZ, BVP_PROMINENCE, EDA_HZ, bvp_features, bvp_peak_metrics,
    detect_bvp_peaks, filter_bvp, longest_finite_run, read_signal,
)


def timing_evidence(folder: Path, participant: str, task: str,
                    bvp: np.ndarray, eda: np.ndarray) -> dict:
    video_path = folder / f'vid_{participant}_{task}.avi'
    with av.open(str(video_path)) as container:
        video = container.streams.video[0]
        time_base = video.time_base
        stream_info = dict(
            name=video_path.name, frames=video.frames, video_start_pts=video.start_time,
            time_base=str(time_base), fps=float(video.average_rate) if video.average_rate else None,
            duration_s=float(video.duration * time_base) if video.duration is not None and time_base else None,
            container_metadata_keys=sorted(container.metadata), stream_metadata_keys=sorted(video.metadata),
        )
    timing_name = re.compile(r'tag|sync|tim(?:e|ing)|marker|offset', re.IGNORECASE)
    sidecars = sorted(path.name for path in folder.iterdir() if path.is_file() and timing_name.search(path.stem))
    return dict(
        participant=participant, task=task, alignment_status='provisional', video=stream_info,
        bvp=dict(rate_hz=BVP_HZ, samples=int(bvp.size), nominal_duration_s=bvp.size / BVP_HZ),
        eda=dict(rate_hz=EDA_HZ, samples=int(eda.size), nominal_duration_s=eda.size / EDA_HZ),
        timing_named_files=sidecars,
        release_description='Paper sections 2.2 and 2.3 describe E4 event markers at acquisition and the released task clips.',
        source_paper='https://lead.ube.fr/wp-content/uploads/2025/04/Meziati_Sabour_et_al._2023.pdf',
        decision='Duration and video-relative PTS do not establish the offset to the untimestamped signal columns.',
    )


def check_bvp(bvp: np.ndarray, window_seconds: int):
    width = window_seconds * BVP_HZ
    rows, examples = [], []
    task_peaks = None
    if len(bvp) >= width and np.isfinite(bvp).all() and np.ptp(bvp) != 0:
        task_peaks = detect_bvp_peaks(filter_bvp(bvp))
    for start in range(0, len(bvp), width):
        stop = start + width
        samples = bvp[start:stop]
        reference = bvp_features(samples, width)
        row = dict(window_start_s=start / BVP_HZ, window_end_s=stop / BVP_HZ) | reference
        if reference['bvp_quality'] == 'ok':
            run = longest_finite_run(samples)
            finite = np.flatnonzero(np.isfinite(samples))
            # Locate the selected run in the original sample indices for plotting.
            runs = np.split(finite, np.flatnonzero(np.diff(finite) > 1) + 1)
            run_start = start + int(max(runs, key=len)[0])
            filtered = filter_bvp(run)
            peaks = detect_bvp_peaks(filtered)
            lower, upper = detect_bvp_peaks(filtered, 0.15), detect_bvp_peaks(filtered, 0.25)
            intervals_ms = np.diff(peaks) * (1000 / BVP_HZ)
            change = np.abs(np.diff(intervals_ms))
            largest_change = int(np.argmax(change))
            added = np.setdiff1d(lower, peaks)
            removed = np.setdiff1d(peaks, upper)
            row.update(
                interval_min_ms=float(intervals_ms.min()), interval_max_ms=float(intervals_ms.max()),
                largest_interval_change_ms=float(change[largest_change]),
                largest_change_at_s=(run_start + peaks[largest_change + 1]) / BVP_HZ,
                additional_peaks_at_015=int(added.size), removed_peaks_at_025=int(removed.size),
                first_added_peak_at_015_s=(run_start + int(added[0])) / BVP_HZ if added.size else None,
                rmssd_at_015_ms=bvp_peak_metrics(lower)['bvp_rmssd_ms'],
                rmssd_at_025_ms=bvp_peak_metrics(upper)['bvp_rmssd_ms'],
            )
            if task_peaks is not None:
                within = task_peaks[(task_peaks >= start) & (task_peaks < stop)]
                row.update(whole_task_filter_peak_count=int(within.size),
                           whole_task_filter_rmssd_ms=bvp_peak_metrics(within)['bvp_rmssd_ms'])
            center = int(added[0] if added.size else removed[0] if removed.size else peaks[largest_change + 1])
            examples.append((start / BVP_HZ, run_start, center, filtered, peaks, added, removed))
        rows.append(row)
    return rows, examples


def draw_peaks(examples, output: Path, task_label: str) -> None:
    figure = Figure(figsize=(10, 2.3 * len(examples) + 0.7), layout='constrained')
    FigureCanvasAgg(figure)
    for axis, (window_start, run_start, center, wave, peaks, added, removed) in zip(
        figure.subplots(len(examples), 1, squeeze=False)[:, 0], examples
    ):
        left = max(0, center - 6 * BVP_HZ)
        right = min(len(wave), center + 6 * BVP_HZ)
        times = (run_start + np.arange(len(wave))) / BVP_HZ
        axis.plot(times[left:right], wave[left:right], color='#255578', lw=1.4, label='Filtered BVP')
        for indices, color, mark, label in (
            (peaks, '#15745a', 'o', f'Peaks at {BVP_PROMINENCE:.2f}'),
            (added, '#c34b16', 'x', 'Additional at 0.15'),
            (removed, '#8d4a9c', 's', 'Removed at 0.25'),
        ):
            shown = indices[(indices >= left) & (indices < right)]
            if shown.size:
                axis.scatter(times[shown], wave[shown], color=color, marker=mark, s=32, zorder=4, label=label)
        axis.set_title(f'Window starting at {window_start:g} s', loc='left')
        axis.set_ylabel('Filtered BVP')
        axis.grid(axis='x', alpha=0.22)
        axis.legend(loc='upper left', bbox_to_anchor=(1.005, 1), fontsize=8, frameon=False)
    axis.set_xlabel('Time from BVP file start (s)')
    figure.suptitle(f'{task_label} BVP peak inspection')
    figure.savefig(output, dpi=170)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--participant', required=True)
    parser.add_argument('--task', choices=('T1', 'T2', 'T3'), required=True)
    parser.add_argument('--window-seconds', type=int, default=60, choices=(30, 60, 90))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r's(?:[1-9]|[1-4]\d|5[0-6])', args.participant):
        parser.error('Use a valid UBFC-Phys participant ID.')
    if args.output_dir.exists():
        parser.error('--output-dir must be a new path.')
    try:
        label = f'{args.participant}_{args.task}'
        bvp = read_signal(args.folder / f'bvp_{label}.csv')
        eda = read_signal(args.folder / f'eda_{label}.csv')
        timing = timing_evidence(args.folder, args.participant, args.task, bvp, eda)
        rows, examples = check_bvp(bvp, args.window_seconds)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (args.output_dir / 'timing.json').open('x', encoding='utf-8') as file:
            json.dump(timing, file, indent=2)
            file.write('\n')
        with (args.output_dir / 'bvp_peak_checks.csv').open('x', encoding='utf-8', newline='') as file:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        if examples:
            draw_peaks(examples, args.output_dir / 'bvp_peaks.png', label)
    except (OSError, ValueError, IndexError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote timing evidence and peak checks for {len(rows)} windows to {args.output_dir}')


if __name__ == '__main__':
    main()
