"""Prepare one authorized UBFC-Phys window for local browser video processing tests."""

import argparse
import json
import re
import struct
from dataclasses import asdict
from pathlib import Path

import av
import mediapipe as mp

from extract_single_modality import TASK_SECONDS, WINDOW_SECONDS
from train_random_forest import input_hash
from visual_features import Observation, POINT_INDICES, Window, facial_geometry, make_video_detector


MAGIC = b'UBFCV1\r\n'


def prepare(video, model, start, output):
    identity = re.fullmatch(r'vid_(s[0-9]+)_(T[123])\.avi', video.name)
    if not identity:
        raise ValueError('Use an original UBFC-Phys video named vid_s51_T1.avi or equivalent.')
    if start not in range(0, TASK_SECONDS, WINDOW_SECONDS):
        raise ValueError('Choose a start on the original 60-second task grid.')
    start_ms = start * 1000
    width_ms = WINDOW_SECONDS * 1000
    durations = []
    window = Window()
    last = -1
    observed_end = 0
    model_sha256 = input_hash(model)['sha256']
    with av.open(str(video)) as source, make_video_detector(model, mp) as detector:
        stream = source.streams.video[0]
        encoder = av.CodecContext.create('mjpeg', 'w')
        encoder.width = stream.width
        encoder.height = stream.height
        encoder.pix_fmt = 'yuvj420p'
        decoder = av.CodecContext.create('mjpeg', 'r')
        origin = None
        output.write(MAGIC)
        for frame in source.decode(stream):
            if frame.pts is None or not frame.time_base:
                raise ValueError('A video frame has no presentation timestamp.')
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            relative = pts - origin
            timestamp = int(relative * 1000) - start_ms
            if timestamp < 0:
                continue
            if timestamp >= width_ms:
                break
            if timestamp <= last:
                raise ValueError('Frame timestamps within the window must increase strictly.')
            last = timestamp
            duration = frame.duration * frame.time_base
            if not duration and stream.average_rate:
                duration = 1 / stream.average_rate
            end = int((relative + duration) * 1000) - start_ms
            if end <= timestamp:
                raise ValueError('A video frame has no positive duration.')
            observed_end = max(observed_end, end)
            payload = b''
            face = []
            if not frame.is_corrupt:
                payload, = map(bytes, encoder.encode(frame.reformat(format='yuvj420p')))
                image, = decoder.decode(av.Packet(payload))
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=image.to_ndarray(format='rgb24'))
                face = detector.detect_for_video(rgb, timestamp).face_landmarks
            geometry = facial_geometry({index: (face[0][index].x * stream.width, face[0][index].y * stream.height)
                                        for index in POINT_INDICES}) if face else None
            window.add(Observation(timestamp, end, bool(face), geometry))
            output.write(payload)
            durations.append([timestamp, end, len(payload)])
        if not durations:
            raise ValueError('No video frames were available in the selected window.')
    summary = asdict(window.summarize(0, width_ms, min(width_ms, observed_end)))
    metadata = json.dumps({
        'version': 1, 'width': stream.width, 'height': stream.height, 'modelSha256': model_sha256,
        'participant': identity[1], 'task': identity[2], 'startSeconds': start, 'windowSeconds': WINDOW_SECONDS,
        'source': video.name, 'frames': durations, 'pythonReference': summary, 'mediapipeVersion': mp.__version__,
    }, separators=(',', ':'), allow_nan=False).encode('utf-8')
    output.write(metadata)
    output.write(struct.pack('<I', len(metadata)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != '.ubfcframes':
        parser.error('--output must be a new .ubfcframes file.')
    pending = args.output.with_suffix('.part')
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise ValueError('Use a new frame bundle filename.')
        with pending.open('xb') as file:
            try:
                summary = prepare(args.video, args.model, args.start, file)
            except BaseException:
                file.close()
                pending.unlink()
                raise
        pending.rename(args.output)
    except (OSError, ValueError, IndexError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f"Wrote {args.output} with {summary['decoded_frames']} frames. Python quality {summary['quality_status']}.")


if __name__ == '__main__':
    main()
