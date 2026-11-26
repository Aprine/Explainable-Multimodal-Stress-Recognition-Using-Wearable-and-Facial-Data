'use strict';

function demoSignals(config) {
  const recordings = [];
  for (const modality of ['bvp', 'eda']) {
    const rate = config.sampleRates[modality];
    const participant = Object.keys(config.streams[modality].models)[0];
    const samples = Float64Array.from({length: config.taskSeconds * rate}, (_, index) => {
      const t = index / rate;
      return modality === 'bvp'
        ? Math.sin(2 * Math.PI * t * 1.2 + 0.3 * Math.sin(t * 0.11)) + 0.15 * Math.sin(2 * Math.PI * t * 2.4)
        : 1.0 + 0.002 * t + 0.1 * Math.sin(t * 0.1);
    });
    recordings.push({modality, participant, samples, file: null});
  }
  return recordings;
}

function qualityChecks(config, demo) {
  const [bvp, eda] = demo;
  const size = config.sampleRates.bvp * config.windowSeconds;
  const pulse = bvp.samples.slice(0, size);
  const spacedGaps = pulse.map((value, index) => index % 50 === 0 ? NaN : value);
  const slowPulse = pulse.map((_, index) => Math.sin(2 * Math.PI * 0.4 * index / config.sampleRates.bvp));
  const tests = [
    ['Missing BVP input', bvp, pulse.subarray(0, 0), 'low_coverage'],
    ['Short EDA window', eda, eda.samples.subarray(0, config.sampleRates.eda * 40), 'low_coverage'],
    ['Fragmented BVP input', bvp, spacedGaps, 'fragmented'],
    ['Flat BVP input', bvp, new Float64Array(size), 'flat_signal'],
    ['Too few usable pulse intervals', bvp, slowPulse, 'insufficient_pulse_intervals'],
  ];
  return tests.map(([name, signal, samples, expectedQuality]) => {
    const stream = config.streams[signal.modality];
    const result = processPhysiology(config, signal.modality, samples, stream, stream.models[signal.participant]);
    const predictionSuppressed = result.prediction === undefined && result.taskScore === undefined;
    return {name, expectedQuality, quality: result.quality, predictionSuppressed,
      passed: result.quality === expectedQuality && predictionSuppressed};
  });
}

async function readRecordings(config, files) {
  const seen = new Set();
  const recordings = [];
  for (const file of files) {
    const match = /^(bvp|eda)_(s\d+)_(T[123])\.csv$/i.exec(file.name);
    if (!match) throw new Error('Select UBFC-Phys files named like bvp_s51_T1.csv or eda_s51_T1.csv.');
    const [, mode, subject, stage] = match;
    const modality = mode.toLowerCase();
    const participant = subject.toLowerCase();
    const task = stage.toUpperCase();
    if (!Object.hasOwn(config.streams[modality].models, participant)) {
      throw new Error('This build has no held-out model for ' + participant + '.');
    }
    const key = [modality, participant, task].join('/');
    if (seen.has(key)) throw new Error('Select one recording for ' + key + '.');
    seen.add(key);
    if (file.size > 2 * 1024 ** 2) throw new Error('The signal CSV exceeds 2 MB.');
    const samples = parseSignalCsv(await file.text());
    recordings.push({modality, participant, task, samples, file: file.name});
  }
  return recordings;
}

function comparePhysiology(reference, result, config) {
  if (!reference) return null;
  if (result.quality !== reference.quality) return {matches: false, maxFeatureDifference: null, scoreDifference: null};
  if (result.quality !== 'ok') return {matches: true, maxFeatureDifference: null, scoreDifference: null};
  const maxFeatureDifference = Math.max(...result.features.map((value, index) => Math.abs(value - reference.features[index])));
  const scoreDifference = Math.abs(result.taskScore - reference.taskScore);
  return {maxFeatureDifference, scoreDifference, matches: maxFeatureDifference <= config.featureTolerance &&
    scoreDifference <= config.scoreTolerance && result.prediction === reference.prediction};
}

async function benchmarkPhysiology(config, recordings, controls) {
  const modalities = {};
  for (const {modality, participant, task, samples, file} of recordings) {
    const stream = config.streams[modality];
    const model = stream.models[participant];
    const rate = config.sampleRates[modality];
    const rows = modalities[modality] ??= [];
    for (let start = 0; start < config.taskSeconds; start += config.windowSeconds) {
      await controls.pause();
      controls.checkVisible();
      const buffer = samples.subarray(start * rate, (start + config.windowSeconds) * rate);
      const reference = task ? config.reference[modality][participant].find(
        row => row.task === task && row.start === start,
      ) : null;
      const calculate = () => processPhysiology(config, modality, buffer, stream, model);
      const first = calculate();
      const timings = [];
      if (first.quality === 'ok') {
        for (let round = 1; round <= BENCHMARK_ROUNDS; round++) {
          const {result, ...timing} = measureRepeated(calculate, controls.clock);
          if (result.quality !== first.quality || result.prediction !== first.prediction || result.taskScore !== first.taskScore) {
            throw new Error('Repeated processing returned different results.');
          }
          timings.push({round, ...timing});
        }
      }
      rows.push({file, task: task ?? null, modelId: model.id, start, quality: first.quality,
        reference: comparePhysiology(reference, first, config), timings});
      controls.onWindow();
    }
  }
  await controls.pause();
  controls.checkVisible();
  return Object.fromEntries(Object.entries(modalities).map(([modality, windows]) => {
    const accepted = windows.filter(window => window.quality === 'ok').length;
    const checked = windows.filter(window => window.reference !== null);
    return [modality, {accepted, rejected: windows.length - accepted,
      referenceChecked: checked.length, outputMismatches: checked.filter(window => !window.reference.matches).length,
      ...summarizeBenchmark(windows.flatMap(window => window.timings)), windows}];
  }));
}

function initPhysiologyBenchmark() {
  const get = id => document.getElementById(id);
  const config = JSON.parse(get('physiology-data').textContent);
  const demo = demoSignals(config);
  const input = get('physiology-files');
  const device = get('physiology-device');
  const run = get('physiology-run');
  const download = get('physiology-export');
  const status = get('physiology-status');
  const panel = get('physiology-results');
  let report;

  function text(tag, value, className = '') {
    const element = document.createElement(tag);
    element.textContent = value;
    element.className = className;
    return element;
  }

  function reset() {
    report = null;
    download.disabled = true;
    panel.hidden = true;
    const count = input.files.length;
    get('physiology-source').textContent = count ? count + ' local CSV file(s) selected' : 'Synthetic demo signals · 6 windows';
  }
  input.addEventListener('change', reset);
  reset();

  run.addEventListener('click', async () => {
    reset();
    const local = input.files.length > 0;
    input.disabled = device.disabled = run.disabled = true;
    let wasHidden = document.hidden;
    const noteVisibility = () => { wasHidden ||= document.hidden; };
    document.addEventListener('visibilitychange', noteVisibility);
    try {
      status.textContent = local ? 'Reading signal files on this device…' : 'Preparing synthetic signals…';
      const recordings = local ? await readRecordings(config, input.files) : demo;
      const total = recordings.length * (config.taskSeconds / config.windowSeconds);
      let done = 0;
      const modalities = await benchmarkPhysiology(config, recordings, {
        clock: () => performance.now(),
        pause: () => new Promise(resolve => setTimeout(resolve, 0)),
        checkVisible: () => {
          if (wasHidden || document.hidden) throw new Error('The page went into the background. Run the benchmark again.');
        },
        onWindow: () => { status.textContent = 'Processed ' + (++done) + '/' + total + ' windows…'; },
      });
      const quality = qualityChecks(config, demo);
      report = {version: 1, mode: 'ubfc_physiology_processing_benchmark', source: local ? 'selected_csv' : 'synthetic',
        measuredAt: new Date().toISOString(), deviceDescription: device.value.trim() || null,
        browser: {userAgent: navigator.userAgent, protocol: location.protocol},
        baseline: config.baseline, modelPackage: config.modelPackageSource, windowSeconds: config.windowSeconds,
        method: {scope: 'quality_checks_feature_extraction_and_prediction', rounds: BENCHMARK_ROUNDS,
          minimumBatchMs: MINIMUM_BATCH_MS, featureTolerance: config.featureTolerance, scoreTolerance: config.scoreTolerance},
        modalities, quality};
      const cards = Object.entries(modalities).map(([modality, row]) => {
        const card = text('article', '', 'benchmark-result');
        const speed = row.medianMs === null ? 'Timing unavailable' :
          'Median ' + row.medianMs.toFixed(3) + ' ms · P95 ' + row.p95Ms.toFixed(3) + ' ms';
        card.append(text('h3', modality.toUpperCase()), text('p', speed),
          text('p', row.accepted + ' accepted · ' + row.rejected + ' rejected'),
          text('p', row.timedBatchCount + '/' + row.batchCount + ' timed batches'));
        if (row.referenceChecked) card.append(text('p', row.outputMismatches + '/' + row.referenceChecked + ' reference mismatches'));
        return card;
      });
      get('physiology-timings').replaceChildren(...cards);
      get('physiology-quality').replaceChildren(...quality.map(check => {
        const message = check.passed ? 'Prediction withheld' : 'Unexpected result';
        return text('li', check.name + ' · ' + message + ' (' + check.quality.replaceAll('_', ' ') + ')');
      }));
      panel.hidden = false;
      download.disabled = false;
      status.textContent = 'Benchmark complete.';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      document.removeEventListener('visibilitychange', noteVisibility);
      input.disabled = device.disabled = run.disabled = false;
    }
  });

  download.addEventListener('click', () => {
    if (!report) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2) + '\n'], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'ubfc-physiology-benchmark-' + report.measuredAt.replace(/[:.]/g, '-') + '.json';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = 'Benchmark JSON prepared for download.';
  });
}

if (typeof document !== 'undefined') initPhysiologyBenchmark();
