'use strict';

function faceGeometry(face, width, height, landmarks) {
  if (!face?.length) return null;
  const {eye_groups: eyes, mouth_group: mouth, motion_group: motion,
    motion_reference_eye_corners: [left, right]} = landmarks;
  const points = new Map([...new Set([...eyes.flat(), ...mouth, ...motion])].map(index => {
    const point = face[index];
    return [index, [point?.x * width, point?.y * height]];
  }));
  if ([...points.values()].some(point => !point.every(Number.isFinite))) return null;
  const distance = (a, b) => Math.hypot(points.get(b)[0] - points.get(a)[0], points.get(b)[1] - points.get(a)[1]);
  const eyeWidths = eyes.map(([a, b]) => distance(a, b));
  const mouthWidth = distance(mouth[0], mouth[1]);
  const separation = distance(left, right);
  if (Math.min(...eyeWidths, mouthWidth, separation) <= 1e-9) return null;
  const [x0, y0] = points.get(left);
  const axisX = (points.get(right)[0] - x0) / separation;
  const axisY = (points.get(right)[1] - y0) / separation;
  const shape = motion.map(index => {
    const [x, y] = points.get(index);
    return [((x - x0) * axisX + (y - y0) * axisY) / separation,
      (-(x - x0) * axisY + (y - y0) * axisX) / separation];
  });
  const eye = eyes.reduce((sum, [, , a, b, c, d], index) =>
    sum + (distance(a, b) + distance(c, d)) / (2 * eyeWidths[index]), 0) / eyes.length;
  return {eye, mouth: distance(mouth[2], mouth[3]) / mouthWidth, shape};
}

function median(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

class VisualWindow {
  constructor(maxGap) {
    this.maxGap = maxGap;
    this.decoded = 0;
    this.faces = 0;
    this.observedEnd = 0;
    this.eyes = [];
    this.mouths = [];
    this.motion = [];
    this.previous = null;
  }

  add(timestamp, end, detected, geometry) {
    this.decoded++;
    this.faces += Number(detected);
    this.observedEnd = Math.max(this.observedEnd, end);
    if (!geometry) {
      this.previous = null;
      return;
    }
    this.eyes.push(geometry.eye);
    this.mouths.push(geometry.mouth);
    if (this.previous) {
      const delta = timestamp - this.previous.timestamp;
      if (delta > 0 && delta <= this.maxGap) {
        const movement = geometry.shape.reduce((sum, [x, y], index) => {
          const [oldX, oldY] = this.previous.shape[index];
          return sum + Math.hypot(x - oldX, y - oldY);
        }, 0) / geometry.shape.length;
        this.motion.push(movement * 1000 / delta);
      }
    }
    this.previous = {timestamp, shape: geometry.shape};
  }

  summarize(windowMs) {
    let quality = 'ok';
    if (!this.decoded) quality = 'no_frames';
    else if (this.observedEnd < windowMs) quality = 'partial_window';
    else if (!this.faces) quality = 'no_face';
    else if (this.faces * 10 < this.decoded * 9) quality = 'low_face_coverage';
    else if (!this.motion.length) quality = 'insufficient_geometry';
    const summary = {quality, decodedFrames: this.decoded, faceFrames: this.faces,
      geometryFrames: this.eyes.length, motionPairs: this.motion.length, observedEndMs: Math.min(windowMs, this.observedEnd)};
    return quality === 'ok' ? {...summary, features: [median(this.eyes), median(this.mouths), median(this.motion)]} : summary;
  }
}
