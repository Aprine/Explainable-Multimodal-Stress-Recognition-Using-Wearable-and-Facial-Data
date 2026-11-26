'use strict';

function signalQuantile(sorted, fraction) {
  const position = (sorted.length - 1) * fraction;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const weight = position - lower;
  const difference = sorted[upper] - sorted[lower];
  return weight < 0.5 ? sorted[lower] + difference * weight : sorted[upper] - difference * (1 - weight);
}

function finiteSegment(samples) {
  let start = 0;
  let bestStart = 0;
  let bestLength = 0;
  let finite = 0;
  samples.forEach((value, index) => {
    if (!Number.isFinite(value)) {
      start = index + 1;
      return;
    }
    finite++;
    const length = index + 1 - start;
    if (length > bestLength) {
      bestLength = length;
      bestStart = start;
    }
  });
  return {finite, run: samples.slice(bestStart, bestStart + bestLength)};
}

function bvpFilter(run, filter, median) {
  const {sos, zi, padLength} = filter;
  const last = run.length - 1;
  const samples = new Float64Array(run.length + padLength * 2);
  for (let index = 0; index < samples.length; index++) {
    const source = index - padLength;
    if (source < 0) samples[index] = 2 * (run[0] - median) - (run[-source] - median);
    else if (source > last) samples[index] = 2 * (run[last] - median) - (run[2 * last - source] - median);
    else samples[index] = run[source] - median;
  }
  // Two passes with odd padding and steady-state filter states, as in scipy.signal.sosfiltfilt.
  function pass() {
    const edge = samples[0];
    sos.forEach(([b0, b1, b2, , a1, a2], section) => {
      let [d0, d1] = zi[section].map(state => state * edge);
      for (let index = 0; index < samples.length; index++) {
        const input = samples[index];
        const output = b0 * input + d0;
        d0 = b1 * input - a1 * output + d1;
        d1 = b2 * input - a2 * output;
        samples[index] = output;
      }
    });
  }
  pass();
  samples.reverse();
  pass();
  return samples.reverse().subarray(padLength, samples.length - padLength);
}

function pulsePeaks(signal, distance, prominence) {
  const candidates = [];
  for (let index = 1; index < signal.length - 1; index++) {
    if (signal[index] <= signal[index - 1]) continue;
    let end = index;
    while (end < signal.length - 1 && signal[end + 1] === signal[index]) end++;
    if (end < signal.length - 1 && signal[end + 1] < signal[index]) {
      candidates.push(Math.floor((index + end) / 2));
    }
    index = end;
  }
  const excluded = new Uint8Array(signal.length);
  const spaced = [];
  candidates.sort((a, b) => signal[b] - signal[a] || b - a).forEach(peak => {
    if (excluded[peak]) return;
    spaced.push(peak);
    excluded.fill(1, Math.max(0, peak - distance + 1), Math.min(signal.length, peak + distance));
  });
  return spaced.sort((a, b) => a - b).filter(peak => {
    const height = signal[peak];
    let left = height;
    let right = height;
    for (let index = peak - 1; index >= 0 && signal[index] <= height; index--) {
      left = Math.min(left, signal[index]);
    }
    for (let index = peak + 1; index < signal.length && signal[index] <= height; index++) {
      right = Math.min(right, signal[index]);
    }
    return height - Math.max(left, right) >= prominence;
  });
}

function extractBvp(samples, expected, config) {
  const {finite, run} = finiteSegment(samples);
  if (finite * 100 < expected * 95) return {quality: 'low_coverage'};
  if (run.length * 5 < expected * 4) return {quality: 'fragmented'};
  const sorted = run.slice().sort((a, b) => a - b);
  if (sorted[0] === sorted[sorted.length - 1]) return {quality: 'flat_signal'};
  const waveform = bvpFilter(run, config.bvpFilter, signalQuantile(sorted, 0.5));
  const amplitude = waveform.slice().sort();
  const threshold = config.prominenceFactor * (signalQuantile(amplitude, 0.95) - signalQuantile(amplitude, 0.05));
  const rate = config.sampleRates.bvp;
  const peaks = pulsePeaks(waveform, Math.ceil(0.30 * rate), threshold);
  const intervals = [];
  let previous = null;
  let squared = 0;
  let pairs = 0;
  for (let index = 1; index < peaks.length; index++) {
    const interval = (peaks[index] - peaks[index - 1]) / rate;
    if (interval < 0.30 || interval > 2.0) {
      previous = null;
      continue;
    }
    intervals.push(interval);
    if (previous !== null) {
      squared += (interval - previous) ** 2;
      pairs++;
    }
    previous = interval;
  }
  if (intervals.length < 3 || pairs < 2) return {quality: 'insufficient_pulse_intervals'};
  const mean = intervals.reduce((sum, value) => sum + value, 0) / intervals.length;
  intervals.sort((a, b) => a - b);
  return {quality: 'ok', features: [60 / mean, 1000 * signalQuantile(intervals, 0.5), 1000 * Math.sqrt(squared / pairs)]};
}

function extractEda(samples, expected) {
  const values = samples.filter(Number.isFinite);
  if (values.length * 100 < expected * 95) return {quality: 'low_coverage'};
  values.sort((a, b) => a - b);
  return {quality: 'ok', features: [signalQuantile(values, 0.5), signalQuantile(values, 0.75) - signalQuantile(values, 0.25)]};
}

function processPhysiology(config, modality, samples, stream, model) {
  const expected = config.windowSeconds * config.sampleRates[modality];
  const measured = modality === 'bvp' ? extractBvp(samples, expected, config) : extractEda(samples, expected);
  return measured.quality === 'ok' ? {...measured, ...predictForest(stream, model, measured.features)} : measured;
}

function parseSignalCsv(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r\n|\n|\r/);
  if (lines.at(-1) === '') lines.pop();
  if (!lines.length) throw new Error('The recording has no samples.');
  return Float64Array.from(lines, (line, index) => {
    const value = line.trim().replace(/^"([^"]*)"$/, '$1').trim();
    if (/^(?:|na|n\/a|nan|[+-]?inf(?:inity)?)$/i.test(value)) return NaN;
    if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value)) {
      throw new Error('Expected one numeric sample on row ' + (index + 1) + '.');
    }
    return Number(value);
  });
}
