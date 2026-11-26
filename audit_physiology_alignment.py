"""Audit UBFC-Phys timing and prepare windows when reviewed offsets are supplied."""

import argparse
import csv
import json
import re
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path

from align_features import BVP_HZ, EDA_HZ, bvp_features, eda_features, read_signal, sample_window
from build_dataset_manifest import find_participants
from extract_single_modality import TASK_LABELS, TASK_SECONDS, WINDOW_SECONDS


TIMING_NAME = re.compile(r'tag|sync|time|timing|marker|offset|trim|segment|clock', re.IGNORECASE)
PAPER = 'https://lead.ube.fr/wp-content/uploads/2025/04/Meziati_Sabour_et_al._2023.pdf'


def load_offsets(path):
    offsets = {}
    if path is None:
        return offsets
    with path.open(encoding='utf-8-sig', newline='') as file:
        fields = {'participant', 'task', 'eda_minus_bvp_start_s', 'evidence_reference'}
        reader = csv.DictReader(file)
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError('The reviewed offsets CSV is missing a required column.')
        for row in reader:
            key = row['participant'], row['task']
            reference = row['evidence_reference'].strip()
            if key in offsets or not reference:
                raise ValueError(f'Duplicate or undocumented reviewed offset for {key}.')
            offsets[key] = Fraction(row['eda_minus_bvp_start_s']), reference
    return offsets


def read_clip(folder, task, channel, rate):
    path = folder / task[f'{channel}_file']
    with path.open('rb') as file:
        digest = file_digest(file, 'sha256').hexdigest()
    if digest != task[f'{channel}_sha256']:
        raise ValueError(f'{path.name} differs from the inventoried file.')
    samples = read_signal(path)
    possible_e4_header = len(samples) >= 2 and 946684800 <= samples[0] < 4102444800 and samples[1] == rate
    return samples, {
        f'{channel}_sha256': digest,
        f'{channel}_sample_rows': len(samples),
        f'{channel}_nominal_seconds': len(samples) / rate if not possible_e4_header else '',
        f'{channel}_possible_e4_start_header': bool(possible_e4_header),
    }


def paired_windows(participant, task, bvp, eda, eda_offset, evidence):
    overlap_start = max(0, eda_offset)
    overlap_end = min(TASK_SECONDS, Fraction(len(bvp), BVP_HZ), eda_offset + Fraction(len(eda), EDA_HZ))
    for start in range(0, TASK_SECONDS, WINDOW_SECONDS):
        end = start + WINDOW_SECONDS
        if start < overlap_start or end > overlap_end:
            continue
        pulse = sample_window(bvp, BVP_HZ, start, end, Fraction(0))
        conductance = sample_window(eda, EDA_HZ, start, end, eda_offset)
        yield {
            'source': 'physiology', 'window_time_basis': 'bvp_first_sample',
            'participant': participant, 'task': task, 'window_start_s': start, 'window_end_s': end,
            'eda_minus_bvp_start_s': str(eda_offset), 'alignment_status': 'verified', 'alignment_note': evidence,
        } | bvp_features(pulse, WINDOW_SECONDS * BVP_HZ) | eda_features(conductance, WINDOW_SECONDS * EDA_HZ)


def audit(manifest, participants, folders, offsets, prepare_features):
    expected = {(participant, task) for participant in participants for task in TASK_LABELS}
    if offsets.keys() - expected:
        raise ValueError('The reviewed offsets include tasks outside the split plan.')
    with manifest.open(encoding='utf-8-sig', newline='') as file:
        tasks = [row for row in csv.DictReader(file) if row['participant'] in participants]
    keys = {(row['participant'], row['task']) for row in tasks}
    if not expected or keys != expected or len(keys) != len(tasks):
        raise ValueError('The manifest must contain all three tasks exactly once for each eligible participant.')
    ledger, features = [], []
    for task_row in tasks:
        participant, task = task_row['participant'], task_row['task']
        folder = folders[participant]
        candidates = sorted(path.name for path in folder.iterdir() if path.is_file() and TIMING_NAME.search(path.stem))
        session_info = folder / f'info_{participant}.txt'
        bvp, bvp_checks = read_clip(folder, task_row, 'bvp', BVP_HZ)
        eda, eda_checks = read_clip(folder, task_row, 'eda', EDA_HZ)
        offset, reference = offsets.get((participant, task), (None, ''))
        if offset is not None and (bvp_checks['bvp_possible_e4_start_header'] or eda_checks['eda_possible_e4_start_header']):
            raise ValueError('Prepare published sample-only task clips before applying reviewed offsets.')
        if offset is not None and prepare_features:
            features.extend(paired_windows(participant, task, bvp, eda, offset, reference))
        ledger.append({
            'participant': participant, 'task': task,
            'bvp_file': task_row['bvp_file'], 'eda_file': task_row['eda_file'],
            'session_info_file': session_info.name if session_info.is_file() else '',
            'timing_candidate_files': ' | '.join(candidates),
            'eda_minus_bvp_start_s': '' if offset is None else str(offset),
            'alignment_status': 'unverified' if offset is None else 'verified',
            'evidence_reference': reference,
            'release_documentation': PAPER + ' (sections 2.2 and 2.3); UBFC/READ_ME.pdf',
        } | bvp_checks | eda_checks)
    return ledger, features


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-manifest', type=Path, required=True)
    parser.add_argument('--split-plan', type=Path, required=True)
    parser.add_argument('--root', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True, help='New per-task timing audit CSV.')
    parser.add_argument('--verified-offsets', type=Path, help='Reviewed release offsets with evidence references.')
    parser.add_argument('--features-output', type=Path, help='New paired feature CSV for verified tasks only.')
    args = parser.parse_args()
    if args.features_output and not args.verified_offsets:
        parser.error('--features-output requires --verified-offsets.')
    outputs = [path for path in (args.output, args.features_output) if path is not None]
    if len({path.resolve() for path in outputs}) != len(outputs) or any(path.exists() or path.suffix.lower() != '.csv' for path in outputs):
        parser.error('Use distinct, new CSV output paths.')
    try:
        plan = json.loads(args.split_plan.read_text(encoding='utf-8-sig'))
        ledger, features = audit(args.task_manifest, set(plan['eligible_participants']), find_participants(args.root),
                                 load_offsets(args.verified_offsets), args.features_output is not None)
        write_csv(args.output, ledger)
        if args.features_output:
            if not features:
                raise ValueError('No complete common windows from the reviewed offsets. The timing audit was written.')
            write_csv(args.features_output, features)
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        parser.exit(1, f'Error: {error}\n')
    verified = sum(row['alignment_status'] == 'verified' for row in ledger)
    print(f'Audited {len(ledger)} task pairs: {verified} verified, {len(ledger) - verified} unverified.')


if __name__ == '__main__':
    main()
