"""Export task-relative facial-geometry features from a local video."""

import argparse
import csv
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from hashlib import file_digest
from math import dist, isfinite
from pathlib import Path
from statistics import fmean, median


Point = tuple[float, float]
EYES = ((33, 133, 160, 144, 158, 153), (362, 263, 385, 380, 387, 373))
MOUTH = (78, 308, 13, 14)
MOTION_POINTS = (1, 13, 14, 61, 291, 159, 145, 386, 374)
POINT_INDICES = sorted({*EYES[0], *EYES[1], *MOUTH, *MOTION_POINTS})
MAX_MOTION_GAP_MS = 200


@dataclass(frozen=True)
class Geometry:
    eye_opening: float
    mouth_opening: float
    shape: tuple[Point, ...]


def facial_geometry(points: dict[int, Point]) -> Geometry | None:
    if any(not all(map(isfinite, points[index])) for index in POINT_INDICES):
        return None

    eye_widths = [dist(points[eye[0]], points[eye[1]]) for eye in EYES]
    mouth_width = dist(points[78], points[308])
    x0, y0 = points[33]
    dx, dy = points[263][0] - x0, points[263][1] - y0
    separation = dist(points[33], points[263])
    if min(*eye_widths, mouth_width, separation) <= 1e-9:
        return None

    eye_opening = fmean(
        (dist(points[upper_a], points[lower_a]) + dist(points[upper_b], points[lower_b]))
        / (2 * width)
        for (_, _, upper_a, lower_a, upper_b, lower_b), width in zip(EYES, eye_widths)
    )

    # Express motion relative to the outer eye corners to remove in-plane
    # translation, rotation and scale changes before comparing frames.
    axis_x, axis_y = dx / separation, dy / separation
    shape = []
    for index in MOTION_POINTS:
        x, y = points[index]
        x, y = x - x0, y - y0
        shape.append(((x * axis_x + y * axis_y) / separation, (-x * axis_y + y * axis_x) / separation))
    return Geometry(eye_opening, dist(points[13], points[14]) / mouth_width, tuple(shape))


@dataclass(frozen=True)
class Observation:
    timestamp_ms: int
    end_ms: int
    detected: bool
    geometry: Geometry | None = None


@dataclass(frozen=True)
class WindowRow:
    window_start_s: float
    window_end_s: float
    observed_end_s: float
    decoded_frames: int
    face_frames: int
    face_coverage: float | None
    geometry_frames: int
    motion_pairs: int
    quality_status: str
    eye_opening_median: float | None
    mouth_opening_median: float | None
    landmark_motion_median_per_s: float | None


@dataclass
class Window:
    decoded_frames: int = 0
    face_frames: int = 0
    eyes: list[float] = field(default_factory=list)
    mouths: list[float] = field(default_factory=list)
    motion: list[float] = field(default_factory=list)
    previous: Observation | None = None

    def add(self, frame: Observation) -> None:
        self.decoded_frames += 1
        self.face_frames += frame.detected
        if frame.geometry is None:
            self.previous = None
            return
        self.eyes.append(frame.geometry.eye_opening)
        self.mouths.append(frame.geometry.mouth_opening)
        if self.previous is not None and self.previous.geometry is not None:
            delta = frame.timestamp_ms - self.previous.timestamp_ms
            if delta <= MAX_MOTION_GAP_MS:
                self.motion.append(
                    fmean(map(dist, self.previous.geometry.shape, frame.geometry.shape)) * 1000 / delta
                )
        self.previous = frame

    def summarize(self, start: int, stop: int, observed_stop: int) -> WindowRow:
        coverage = self.face_frames / self.decoded_frames if self.decoded_frames else None
        if self.decoded_frames == 0:
            status = 'no_frames'
        elif observed_stop < stop:
            status = 'partial_window'
        elif self.face_frames == 0:
            status = 'no_face'
        elif self.face_frames * 10 < self.decoded_frames * 9:
            status = 'low_face_coverage'
        elif not self.motion:
            status = 'insufficient_geometry'
        else:
            status = 'ok'
        return WindowRow(
            start / 1000, stop / 1000, max(start, observed_stop) / 1000, self.decoded_frames,
            self.face_frames, coverage, len(self.eyes), len(self.motion), status,
            median(self.eyes) if status == 'ok' else None,
            median(self.mouths) if status == 'ok' else None,
            median(self.motion) if status == 'ok' else None,
        )


def aggregate_windows(observations: Iterable[Observation], window_seconds: int) -> Iterator[WindowRow]:
    if window_seconds <= 0:
        raise ValueError('The window duration must be positive.')
    width = window_seconds * 1000
    start = 0
    window = Window()
    last_timestamp = -1
    observed_stop = 0
    for frame in observations:
        if frame.timestamp_ms <= last_timestamp:
            raise ValueError('Frame timestamps must increase strictly.')
        while frame.timestamp_ms >= start + width:
            stop = start + width
            yield window.summarize(start, stop, min(stop, observed_stop))
            start = stop
            window = Window()
        window.add(frame)
        last_timestamp = frame.timestamp_ms
        observed_stop = max(observed_stop, frame.end_ms)
    if last_timestamp < 0:
        raise ValueError('No frames could be decoded.')
    yield window.summarize(start, start + width, min(start + width, observed_stop))


def make_video_detector(model: Path, mp):
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def video_observations(path: Path, model: Path, av, mp):
    with av.open(str(path)) as container, make_video_detector(model, mp) as detector:
        if not container.streams.video:
            raise ValueError('The input has no video stream.')
        stream = container.streams.video[0]
        average_rate = stream.average_rate
        first_pts = None
        previous_ms = -1
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError('A video frame lacks a presentation timestamp.')
            pts = frame.pts * frame.time_base
            if first_pts is None:
                first_pts = pts
            relative_time = pts - first_pts
            timestamp_ms = int(relative_time * 1000)
            if timestamp_ms <= previous_ms:
                raise ValueError('Video timestamps are not strictly increasing at millisecond resolution.')
            previous_ms = timestamp_ms
            duration_s = frame.duration * frame.time_base
            if not duration_s and average_rate:
                duration_s = 1 / average_rate
            end_ms = int((relative_time + duration_s) * 1000)
            if frame.is_corrupt:
                yield Observation(timestamp_ms, end_ms, False)
                continue
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format='rgb24'))
            result = detector.detect_for_video(image, timestamp_ms)
            if not result.face_landmarks:
                yield Observation(timestamp_ms, end_ms, False)
                continue
            face = result.face_landmarks[0]
            pixels = {index: (face[index].x * frame.width, face[index].y * frame.height) for index in POINT_INDICES}
            yield Observation(timestamp_ms, end_ms, True, facial_geometry(pixels))


def demo_observations():
    geometry = Geometry(0.25, 0.15, ((0.0, 0.0), (1.0, 0.1)))
    # The first minute contains usable detections. The second contains only 80%.
    for index in range(1200):
        detected = index < 600 or index % 5 != 0
        timestamp_ms = index * 100
        yield Observation(timestamp_ms, timestamp_ms + 100, detected, geometry if detected else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='Use synthetic measurements. No extra packages required.')
    demo.add_argument('--output', required=True, type=Path)
    video = commands.add_parser('video', help='Use one approved local video and the Face Landmarker model.')
    video.add_argument('--input', required=True, type=Path)
    video.add_argument('--model', required=True, type=Path)
    video.add_argument('--output', required=True, type=Path)
    video.add_argument('--participant', required=True, help='Study identifier, e.g. s51.')
    video.add_argument('--task', required=True, choices=('T1', 'T2', 'T3'))
    video.add_argument('--window-seconds', type=int, default=60, choices=(30, 60, 90))
    args = parser.parse_args()
    if args.output.suffix.lower() != '.csv' or args.output.exists():
        parser.error('--output must be a new .csv path.')
    try:
        if args.command == 'video':
            if not args.input.is_file() or not args.model.is_file():
                parser.error('--input and --model must be existing files.')
            try:
                import av
                import mediapipe as mp
            except ImportError as error:
                parser.error(f'Install requirements.txt for video mode: {error}')
            with args.model.open('rb') as model_file:
                model_sha = file_digest(model_file, 'sha256').hexdigest()
            metadata = dict(source='video', participant=args.participant, task=args.task,
                            mediapipe_version=mp.__version__, model_sha256=model_sha)
            rows = list(aggregate_windows(video_observations(args.input, args.model, av, mp), args.window_seconds))
        else:
            metadata = dict(source='synthetic', participant='demo', task='T1', mediapipe_version='', model_sha256='')
            rows = list(aggregate_windows(demo_observations(), 60))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=[*metadata, *(column.name for column in fields(WindowRow))])
            writer.writeheader()
            writer.writerows(metadata | asdict(row) for row in rows)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'Error: {error}\n')
    print(f'Wrote {len(rows)} windows to {args.output}')


if __name__ == '__main__':
    main()
