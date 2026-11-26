"""Validate device benchmark JSON and summarize the measurements against a replay build."""

import argparse
import json
import math
from datetime import datetime
from html import escape
from pathlib import Path


DATA_MARKER = '<script type="application/json" id="replay-data">'


def read_replay(path):
    html = path.read_text(encoding='utf-8')
    _, marker, tail = html.partition(DATA_MARKER)
    if not marker:
        raise ValueError('The HTML does not contain replay data.')
    replay = json.loads(tail.split('</script>', 1)[0])
    if not replay.get('modelPackageSource'):
        raise ValueError('Use a benchmark replay that records the model package fingerprint.')
    return replay


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def quantile(sorted_values, fraction):
    if not sorted_values:
        return None
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    return sorted_values[lower] + (sorted_values[math.ceil(position)] - sorted_values[lower]) * (position - lower)


def equivalent(value, expected):
    if expected is None:
        return value is None
    return number(value) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)


def validate_report(report, replay):
    if report['version'] != 1 or report['mode'] != 'ubfc_browser_model_benchmark':
        raise ValueError('Unsupported device benchmark format.')
    measured = datetime.fromisoformat(report['measuredAt'])
    if measured.tzinfo is None:
        raise ValueError('Missing measurement time zone.')
    expected_source = {'baseline': replay['baseline'], 'attributions': replay['attributions'],
                       'modelPackage': replay['modelPackageSource']}
    if report['source'] != expected_source:
        raise ValueError('The benchmark was produced from different replay inputs.')
    method = report['method']
    tolerance = replay['modelPackage']['absolute_score_tolerance']
    if (method['clock'], method['warmupPasses'], method['rounds'], method['minimumBatchMs'],
            method['maxBatchRepeats'], method['scoreTolerance']) != ('performance.now', 1, 3, 8, 16384, tolerance):
        raise ValueError('The browser used a different timing method.')
    browser = report['browser']
    label = report['deviceDescription']
    if (not isinstance(browser['userAgent'], str) or not isinstance(browser['protocol'], str)
            or (label is not None and (not isinstance(label, str) or len(label) > 100))):
        raise ValueError('Invalid device metadata.')
    startup = report['startup']
    ready, parse = startup['navigationToReplayReadyMs'], startup['payloadParseMs']
    if not (number(ready) and number(parse) and 0 <= parse <= ready
            and startup['navigationType'] in (None, 'navigate', 'reload', 'back_forward', 'prerender')):
        raise ValueError('Invalid startup measurements.')
    if set(report['modalities']) != set(replay['modalities']):
        raise ValueError('The report must cover every replay modality.')
    for modality, sessions in replay['modalities'].items():
        windows = sum(window['quality'] == 'ok' for session in sessions.values() for window in session)
        row = report['modalities'][modality]
        samples = row['samples']
        count = windows * method['rounds']
        if row['windowCount'] != windows or row['batchCount'] != count or len(samples) != count:
            raise ValueError(f'Incomplete window coverage for {modality}.')
        seen = set()
        durations = []
        for sample in samples:
            round_id, window = sample['round'], sample['window']
            elapsed, repeats = sample['elapsedMs'], sample['repeats']
            if (type(round_id) is not int or not 1 <= round_id <= method['rounds']
                    or type(window) is not int or not 1 <= window <= windows or (round_id, window) in seen):
                raise ValueError(f'Invalid or duplicate window timing for {modality}.')
            seen.add((round_id, window))
            if (type(repeats) is not int or not 0 < repeats <= method['maxBatchRepeats'] or repeats & (repeats - 1)
                    or not number(elapsed) or elapsed < 0 or not equivalent(sample['msPerInference'], elapsed / repeats)):
                raise ValueError(f'Invalid batch timing for {modality}.')
            if elapsed >= method['minimumBatchMs']:
                durations.append(elapsed / repeats)
            elif repeats != method['maxBatchRepeats']:
                raise ValueError(f'The batch for {modality} ended before reaching a timing limit.')
        durations.sort()
        if (row['timedBatchCount'] != len(durations) or not equivalent(row['medianMs'], quantile(durations, 0.5))
                or not equivalent(row['p95Ms'], quantile(durations, 0.95))):
            raise ValueError(f'Reported timing statistics differ from the samples for {modality}.')
        mismatches, difference = row['mismatchCount'], row['maxScoreDifference']
        if (type(mismatches) is not int or not 0 <= mismatches <= count or not number(difference)
                or not 0 <= difference <= 1 + tolerance or (mismatches == 0 and difference > tolerance)):
            raise ValueError(f'Invalid baseline comparison for {modality}.')
    return report


def cell(value):
    text = escape(' '.join(str(value).split()), quote=False)
    escaped = text.replace('\\', '\\\\')
    for character in '|*_~[]' + chr(96):
        escaped = escaped.replace(character, '\\' + character)
    return escaped


def markdown(runs):
    rows = ['# Browser benchmark results', '',
            'Startup and model timings are in milliseconds. The model percentiles summarize per-window batch means.',
            '', '| Run | Timestamp | Device | Opened via | Ready | JSON parse |',
            '|---|---|---|---|---:|---:|']
    for index, report in enumerate(runs, 1):
        startup = report['startup']
        rows.append(f"| {index} | {cell(report['measuredAt'])} | {cell(report['deviceDescription'] or 'Unspecified')} | "
                    f"{cell(report['browser']['protocol'] + ' / ' + (startup['navigationType'] or 'unknown'))} | "
                    f"{startup['navigationToReplayReadyMs']:.1f} | {startup['payloadParseMs']:.1f} |")
    rows.extend(['', '| Run | Input | Timed batches | Median | P95 | Output mismatches | Max score difference |',
                 '|---|---|---:|---:|---:|---:|---:|'])
    for index, report in enumerate(runs, 1):
        for modality, stats in report['modalities'].items():
            median = '—' if stats['medianMs'] is None else f"{stats['medianMs']:.4f}"
            p95 = '—' if stats['p95Ms'] is None else f"{stats['p95Ms']:.4f}"
            rows.append(f"| {index} | {cell(modality)} | {stats['timedBatchCount']}/{stats['batchCount']} | "
                        f"{median} | {p95} | {stats['mismatchCount']} | {stats['maxScoreDifference']:.3g} |")
    rows.extend(['', 'Each row describes one browser run. Compare runs that use the same launch method and device settings.'])
    return '\n'.join(rows) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('reports', type=Path, nargs='+')
    args = parser.parse_args()
    try:
        replay = read_replay(args.replay)
        runs = []
        for path in args.reports:
            try:
                runs.append(validate_report(json.loads(path.read_text(encoding='utf-8-sig')), replay))
            except (TypeError, KeyError, ValueError, OverflowError) as error:
                raise ValueError(f'{path.name}: {error}') from error
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='\n') as file:
            file.write(markdown(runs))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {args.output} with {len(runs)} verified report(s).')


if __name__ == '__main__':
    main()
