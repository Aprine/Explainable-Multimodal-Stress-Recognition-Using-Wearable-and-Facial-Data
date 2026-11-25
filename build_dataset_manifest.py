"""Inventory UBFC-Phys files and screen task windows without extracting features."""

import argparse
import csv
import re
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path

import av
import numpy as np

from align_features import BVP_HZ, EDA_HZ, read_signal


PARTICIPANT_PATTERN = r's(?:[1-9]|[1-4]\d|5[0-6])'
TASKS = ('T1', 'T2', 'T3')
TASK_SECONDS = 180
ISSUE_COLUMNS = ('participant', 'task', 'issue', 'detail')


def find_participants(roots: list[Path]) -> dict[str, Path]:
    folders = {}
    for root in roots:
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or not re.fullmatch(PARTICIPANT_PATTERN, folder.name):
                continue
            if folder.name in folders:
                raise ValueError(f'Participant {folder.name} is present in more than one root.')
            folders[folder.name] = folder
    if not folders:
        raise ValueError('No s1 to s56 participant folders were found directly inside the provided roots.')
    return dict(sorted(folders.items(), key=lambda item: int(item[0][1:])))


def signal_info(path: Path, rate: int, name: str) -> tuple[dict, np.ndarray]:
    empty = np.array([], dtype=float)
    fields = dict(status='missing', samples=None, finite_samples=None, duration_s=None, sha256='', problem='')
    values = empty
    if path.is_file():
        try:
            values = read_signal(path)
            with path.open('rb') as file:
                digest = file_digest(file, 'sha256').hexdigest()
            fields.update(status='read_ok', samples=values.size, finite_samples=int(np.isfinite(values).sum()),
                          duration_s=values.size / rate, sha256=digest)
        except (OSError, ValueError) as error:
            fields.update(status='unreadable', problem=str(error))
            values = empty
    return {f'{name}_{key}': value for key, value in fields.items()}, values


def video_info(path: Path) -> dict:
    row = dict(video_status='missing', video_bytes=None, video_frames=None, video_fps=None,
               video_start_pts=None, video_time_base='', video_duration_s=None, video_problem='')
    if not path.is_file():
        return row
    try:
        row['video_bytes'] = path.stat().st_size
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError('No video stream')
            stream = container.streams.video[0]
            duration = stream.duration * stream.time_base if stream.duration is not None and stream.time_base else None
            row.update(video_status='header_ok', video_frames=stream.frames, video_start_pts=stream.start_time,
                       video_time_base=str(stream.time_base or ''), video_duration_s=float(duration) if duration else None,
                       video_fps=float(stream.average_rate) if stream.average_rate else None)
    except (OSError, ValueError, av.error.FFmpegError) as error:
        row.update(video_status='unreadable', video_problem=str(error))
    return row


def check_questionnaires(folders: dict[str, Path]) -> tuple[dict, list[dict]]:
    by_content = defaultdict(list)
    names_by_participant = {}
    for participant, folder in folders.items():
        names = sorted(path.name for path in folder.glob('selfReportedAnx_*.csv') if path.is_file())
        names_by_participant[participant] = names
        for name in names:
            by_content[(folder / name).read_bytes()].append((participant, name))

    issues, flags = [], {}
    for participant, names in names_by_participant.items():
        expected = f'selfReportedAnx_{participant}.csv'
        if names == [expected]:
            flags[participant] = 'expected_name'
            continue
        flags[participant] = 'absent_or_misnamed'
        notes = [f'Expected {expected}. Found {", ".join(names) if names else "no questionnaire CSV"}.']
        for candidates in by_content.values():
            if any(owner == participant for owner, _ in candidates):
                others = [f'{owner}/{name}' for owner, name in candidates if owner != participant]
                if others:
                    flags[participant] = 'duplicate_with_unexpected_name'
                    notes.append(f'Byte-identical to {", ".join(others)}.')
        issues.append(dict(participant=participant, task='', issue='questionnaire_identity', detail=' '.join(notes)))
    return flags, issues


def load_feature_checks(inputs: list[Path]) -> dict:
    by_window = {}
    columns = ('source', 'participant', 'task', 'window_start_s', 'window_end_s', 'visual_quality',
               'bvp_quality', 'eda_quality', 'alignment_status', 'alignment_note', 'fusion_status')
    for path in inputs:
        with path.open(encoding='utf-8-sig', newline='') as file:
            reader = csv.DictReader(file)
            if not set(columns).issubset(reader.fieldnames or ()):
                raise ValueError(f'{path.name} is not an aligned feature export.')
            for row in reader:
                if row['source'] != 'video' or row['alignment_status'] not in ('verified', 'provisional'):
                    raise ValueError(f'{path.name} contains a synthetic or unsupported alignment result.')
                key = (row['participant'], row['task'], float(row['window_start_s']), float(row['window_end_s']))
                if key in by_window:
                    raise ValueError(f'Multiple feature rows for {key}.')
                by_window[key] = row | {'feature_source_file': path.name}
    return by_window


def build_manifest(folders: dict[str, Path], feature_checks: dict, window_seconds: int):
    questionnaires, issues = check_questionnaires(folders)
    tasks, windows = [], []
    by_digest = defaultdict(list)
    for participant, folder in folders.items():
        info_present = (folder / f'info_{participant}.txt').is_file()
        if not info_present:
            issues.append(dict(participant=participant, task='', issue='missing_session_info', detail='Session TXT was not found.'))
        for task in TASKS:
            suffix = f'{participant}_{task}'
            video_file = f'vid_{suffix}.avi'
            bvp_file, eda_file = f'bvp_{suffix}.csv', f'eda_{suffix}.csv'
            video = video_info(folder / video_file)
            bvp, bvp_values = signal_info(folder / bvp_file, BVP_HZ, 'bvp')
            eda, eda_values = signal_info(folder / eda_file, EDA_HZ, 'eda')
            task_row = dict(participant=participant, task=task, video_file=video_file, bvp_file=bvp_file,
                            eda_file=eda_file, session_info_present=info_present, questionnaire_status=questionnaires[participant])
            tasks.append(task_row | video | bvp | eda)
            for name, fields, expected_status, file_name in (
                ('video', video, 'header_ok', video_file), ('bvp', bvp, 'read_ok', bvp_file), ('eda', eda, 'read_ok', eda_file)
            ):
                if fields[f'{name}_status'] != expected_status:
                    detail = fields[f'{name}_problem'] or file_name
                    issues.append(dict(participant=participant, task=task, issue=f'{name}_{fields[f"{name}_status"]}', detail=detail))
                if digest := fields.get(f'{name}_sha256'):
                    by_digest[(name, digest)].append((participant, task, file_name))

            for start in range(0, TASK_SECONDS, window_seconds):
                stop = start + window_seconds
                bvp_finite = int(np.isfinite(bvp_values[start * BVP_HZ:stop * BVP_HZ]).sum())
                eda_finite = int(np.isfinite(eda_values[start * EDA_HZ:stop * EDA_HZ]).sum())
                bvp_expected, eda_expected = window_seconds * BVP_HZ, window_seconds * EDA_HZ
                video_duration = video['video_duration_s']
                video_extent = 'unknown' if video_duration is None else 'covers_window' if video_duration >= stop else 'short'
                structural_pass = (video_extent == 'covers_window' and bvp_finite * 100 >= bvp_expected * 95
                                   and eda_finite * 100 >= eda_expected * 95)
                observed = feature_checks.pop((participant, task, start, stop), None)
                status = 'not_evaluated' if structural_pass else 'needs_structure_review'
                row = dict(participant=participant, task=task, window_start_s=start, window_end_s=stop,
                           video_header_extent=video_extent, bvp_nominal_finite=bvp_finite, bvp_expected=bvp_expected,
                           eda_nominal_finite=eda_finite, eda_expected=eda_expected, structural_pass=structural_pass,
                           feature_source_file='', visual_quality='not_run', bvp_quality='not_run', eda_quality='not_run',
                           alignment_status='unverified', alignment_note='', fusion_status=status)
                if observed is not None:
                    for key in ('feature_source_file', 'visual_quality', 'bvp_quality', 'eda_quality',
                                'alignment_status', 'alignment_note', 'fusion_status'):
                        row[key] = observed[key]
                    if row['fusion_status'] == 'eligible' and (
                        not structural_pass or row['alignment_status'] != 'verified'
                        or any(row[key] != 'ok' for key in ('visual_quality', 'bvp_quality', 'eda_quality'))
                        or questionnaires[participant] == 'duplicate_with_unexpected_name'
                    ):
                        row['fusion_status'] = 'needs_review'
                windows.append(row)
    if feature_checks:
        raise ValueError(f'Feature checks did not match the selected dataset and window size: {sorted(feature_checks)}.')
    for (name, _), entries in by_digest.items():
        if len(entries) > 1:
            detail = 'Byte-identical files: ' + ', '.join(file_name for _, _, file_name in entries)
            for participant, task, _ in entries:
                issues.append(dict(participant=participant, task=task, issue=f'{name}_duplicate_content', detail=detail))
            duplicate_tasks = {(participant, task) for participant, task, _ in entries}
            for row in windows:
                if (row['participant'], row['task']) in duplicate_tasks and row['fusion_status'] == 'eligible':
                    row['fusion_status'] = 'needs_review'
    return tasks, windows, issues


def write_csv(path: Path, rows: list[dict], columns=None) -> None:
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if columns is None else columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', action='append', type=Path, required=True, help='Directory containing participant folders. Repeat for multiple archive groups.')
    parser.add_argument('--aligned', action='append', type=Path, default=[], help='Previously generated task feature CSV. Repeat as needed.')
    parser.add_argument('--window-seconds', type=int, default=60, choices=(30, 60, 90))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('--output-dir must be a new path.')
    try:
        folders = find_participants(args.root)
        tasks, windows, issues = build_manifest(folders, load_feature_checks(args.aligned), args.window_seconds)
        args.output_dir.mkdir(parents=True)
        write_csv(args.output_dir / 'task_manifest.csv', tasks)
        write_csv(args.output_dir / 'window_manifest.csv', windows)
        write_csv(args.output_dir / 'data_issues.csv', issues, ISSUE_COLUMNS)
    except (OSError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Inventoried {len(folders)} participants, {len(tasks)} tasks and {len(windows)} windows. Recorded {len(issues)} issues.')


if __name__ == '__main__':
    main()
