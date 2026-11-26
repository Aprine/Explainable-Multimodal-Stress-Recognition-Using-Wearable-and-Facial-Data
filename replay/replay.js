'use strict';

const parseStarted = performance.now();
const data = JSON.parse(document.getElementById('replay-data').textContent);
const payloadParseMs = performance.now() - parseStarted;
const get = (id) => document.getElementById(id);
const participant = get('participant');
const missing = get('missing-input');
const timeline = get('timeline');
const play = get('play');
const pace = get('pace');
const streamButtons = [...get('modalities').querySelectorAll('button[data-modality]')];
const taskNames = {T1: 'Rest', T2: 'Speech', T3: 'Arithmetic'};
const featureNames = {
  eye_opening_median: 'Median eye opening',
  mouth_opening_median: 'Median mouth opening',
  landmark_motion_median_per_s: 'Median landmark motion',
  bvp_pulse_rate_bpm: 'Pulse rate',
  bvp_interval_median_ms: 'Median pulse interval',
  bvp_rmssd_ms: 'Pulse interval RMSSD',
  eda_median: 'Median EDA',
  eda_iqr: 'EDA interquartile range',
};
const qualityMessages = {
  simulated_missing_input: 'The selected input stream is being withheld for this replay test.',
  missing_window: 'The source feature table has no record for this window.',
  low_face_coverage: 'Too few video frames contained a detectable face.',
  insufficient_geometry: 'Too few frames contained usable facial geometry.',
  partial_window: 'The source recording did not cover the full window.',
  missing_visual_window: 'The visual feature export has no record for this window.',
  low_coverage: 'There were too few valid signal samples in this window.',
  fragmented: 'The signal did not contain a long enough uninterrupted segment.',
  flat_signal: 'The signal had no variation in its usable segment.',
  insufficient_pulse_intervals: 'Too few usable pulse intervals were detected.',
};

const scales = Object.fromEntries(Object.entries(data.modalities).map(([name, sessions]) => {
  const values = Object.values(sessions).flatMap((windows) => windows.flatMap(
    (window) => window.explanation ? Object.values(window.explanation.shap).map(Math.abs) : [],
  ));
  return [name, Math.max(0.01, ...values)];
}));

let modality = 'visual';
let index = 0;
let timer = null;
let windowButtons = [];

function windows() {
  return data.modalities[modality][participant.value];
}

function stamp(seconds) {
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
}

function interval(window) {
  return `${stamp(window.start)}–${stamp(window.end)}`;
}

function effectiveQuality(window) {
  return missing.checked ? 'simulated_missing_input' : window.quality;
}

function textElement(tag, value, className = '') {
  const element = document.createElement(tag);
  element.textContent = value;
  element.className = className;
  return element;
}

function renderTimeline() {
  timeline.replaceChildren();
  windowButtons = [];
  for (const [task, name] of Object.entries(taskNames)) {
    const group = document.createElement('fieldset');
    group.className = 'task';
    const controls = document.createElement('div');
    controls.className = 'task-windows';
    group.append(textElement('legend', `${task} · ${name}`), controls);
    windows().forEach((window, position) => {
      if (window.task !== task) return;
      const button = textElement('button', interval(window), 'window');
      button.type = 'button';
      button.setAttribute('aria-label', `${task} ${name} ${interval(window)}`);
      button.addEventListener('click', () => seek(position));
      windowButtons.push(button);
      controls.append(button);
    });
    timeline.append(group);
  }
}

function renderExplanation(explanation) {
  const {prediction, taskScore, referenceScore, shap} = explanation;
  get('prediction').textContent = prediction === 0 ? 'Rest' : 'Speech or arithmetic';
  get('score-value').textContent = taskScore.toFixed(3);
  get('score-meter').value = taskScore;
  get('base-score').textContent = referenceScore.toFixed(3);
  const rows = Object.entries(shap).sort((first, second) => Math.abs(second[1]) - Math.abs(first[1]));
  get('attributions').replaceChildren(...rows.map(([key, value]) => {
    const li = document.createElement('li');
    const caption = document.createElement('div');
    caption.className = 'contribution-label';
    const signed = value >= 0 ? `+${value.toFixed(3)}` : `−${Math.abs(value).toFixed(3)}`;
    caption.append(textElement('span', featureNames[key]), textElement('span', signed, 'contribution-value'));
    const track = document.createElement('div');
    track.className = 'track';
    track.setAttribute('aria-hidden', 'true');
    const bar = document.createElement('div');
    bar.className = 'bar';
    bar.dataset.sign = value < 0 ? 'negative' : 'positive';
    bar.style.width = `${50 * Math.abs(value) / scales[modality]}%`;
    track.append(bar);
    li.append(caption, track);
    return li;
  }));
}

function renderModelCheck(window) {
  if (!data.modelPackage) return;
  const result = compareForest(data.modelPackage, modality, participant.value, window);
  const prediction = result.prediction === 0 ? 'Rest' : 'Speech or arithmetic';
  const match = result.matches ? 'Matches the saved label and score' : 'Mismatch with the saved label or score';
  get('model-check').hidden = false;
  get('local-prediction').textContent = `${prediction} · Task-class score ${result.taskScore.toFixed(6)}`;
  get('local-match').textContent = `${match} · Absolute score difference ${result.difference.toExponential(2)}`;
}

function render() {
  const session = windows();
  const window = session[index];
  const quality = effectiveQuality(window);
  const accepted = quality === 'ok';
  const qualityBadge = get('quality');
  qualityBadge.textContent = accepted ? 'Quality accepted' : quality === 'simulated_missing_input' ? 'Simulated missing input' : 'Quality rejected';
  qualityBadge.dataset.kind = accepted ? 'accepted' : 'unavailable';
  get('position').textContent = `Window ${index + 1} of ${session.length} · ${window.task} ${taskNames[window.task]} · ${interval(window)}`;
  get('back').disabled = index === 0;
  get('next').disabled = index === session.length - 1;
  play.textContent = timer === null ? 'Play' : 'Pause';
  windowButtons.forEach((button, position) => {
    button.setAttribute('aria-current', String(position === index));
    button.dataset.unavailable = String(effectiveQuality(session[position]) !== 'ok');
  });

  get('estimate').hidden = !accepted;
  get('no-estimate').hidden = accepted;
  if (accepted) {
    renderExplanation(window.explanation);
    renderModelCheck(window);
  } else {
    get('quality-detail').textContent = qualityMessages[quality] || `The source quality flag for this window is ${quality}.`;
  }
}

function stop() {
  clearInterval(timer);
  timer = null;
}

function seek(position) {
  stop();
  index = position;
  render();
}

function start() {
  timer = setInterval(() => {
    if (index + 1 < windows().length) index += 1;
    else stop();
    render();
  }, Number(pace.value));
}

function selectSession() {
  index = 0;
  stop();
  missing.checked = false;
  get('export-status').textContent = '';
  renderTimeline();
  render();
}

function currentExport() {
  return {
    version: data.version,
    mode: 'recorded_held_out_prediction_replay',
    participant: participant.value,
    modality,
    timeBasis: 'relative_to_each_recorded_task_and_input_stream',
    simulatedMissingInput: missing.checked,
    baseline: data.baseline,
    attributions: data.attributions,
    windows: windows().map((window) => {
      const {features, ...record} = window;
      const status = effectiveQuality(window);
      record.recordedQuality = window.quality;
      record.quality = status;
      record.explanation = status === 'ok' ? window.explanation : null;
      if (data.modelPackage && status === 'ok') {
        record.localInference = compareForest(data.modelPackage, modality, participant.value, window);
      }
      return record;
    }),
  };
}

function downloadJson(report, filename) {
  const file = new Blob([JSON.stringify(report, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportSession() {
  const report = currentExport();
  downloadJson(report, `ubfc-replay-${report.participant}-${report.modality}${report.simulatedMissingInput ? '-missing-test' : ''}.json`);
  get('export-status').textContent = 'Session JSON prepared for download.';
}

function initBenchmark(navigationToReplayReadyMs) {
  const panel = get('device-benchmark');
  const run = get('benchmark-run');
  const exportButton = get('benchmark-export');
  const saveButton = get('benchmark-save');
  const device = get('benchmark-device');
  const status = get('benchmark-status');
  const results = get('benchmark-results');
  const initial = {navigationToReplayReadyMs, payloadParseMs,
    navigationType: performance.getEntriesByType('navigation')[0]?.type ?? null};
  let report;

  get('benchmark-ready').textContent = `${navigationToReplayReadyMs.toFixed(1)} ms`;
  get('benchmark-parse').textContent = `${payloadParseMs.toFixed(1)} ms`;
  saveButton.hidden = panel.dataset.saveMode !== 'local';
  panel.hidden = false;

  run.addEventListener('click', async () => {
    report = null;
    exportButton.disabled = true;
    saveButton.disabled = true;
    run.disabled = true;
    device.disabled = true;
    results.hidden = true;
    stop();
    render();
    const replayControls = [get('session-toolbar'), get('session-dashboard')];
    for (const control of replayControls) control.inert = true;
    let wasHidden = document.hidden;
    const noteVisibility = () => { wasHidden ||= document.hidden; };
    document.addEventListener('visibilitychange', noteVisibility);
    status.textContent = 'Starting benchmark…';
    try {
      const modalities = await benchmarkReplay(data, {
        clock: () => performance.now(),
        pause: () => new Promise(resolve => setTimeout(resolve, 0)),
        checkVisible: () => {
          if (wasHidden || document.hidden) throw new Error('The page went into the background. Run the benchmark again.');
        },
        onProgress: (done, total) => { status.textContent = `Measuring window batches (${done} of ${total})…`; },
      });
      const names = {visual: 'Visual', bvp: 'BVP', eda: 'EDA'};
      const cards = Object.entries(modalities).map(([name, measurements]) => {
        const {medianMs, p95Ms, batchCount, timedBatchCount, mismatchCount} = measurements;
        const card = textElement('article', '', 'benchmark-result');
        const speed = medianMs === null ? 'Timer resolution insufficient' :
          `Median ${medianMs.toFixed(3)} ms · P95 ${p95Ms.toFixed(3)} ms`;
        card.append(textElement('h3', names[name]), textElement('p', speed),
          textElement('p', `${timedBatchCount}/${batchCount} timed batches · ${mismatchCount} output mismatches`));
        return card;
      });
      report = {
        version: 1,
        mode: 'ubfc_browser_model_benchmark',
        measuredAt: new Date().toISOString(),
        browser: {userAgent: navigator.userAgent, protocol: location.protocol},
        deviceDescription: device.value.trim() || null,
        source: {baseline: data.baseline, attributions: data.attributions, modelPackage: data.modelPackageSource},
        startup: initial,
        method: {clock: 'performance.now', warmupPasses: 1, rounds: BENCHMARK_ROUNDS,
          minimumBatchMs: MINIMUM_BATCH_MS, maxBatchRepeats: MAX_BATCH_REPEATS,
          scoreTolerance: data.modelPackage.absolute_score_tolerance,
          summary: 'linear quantiles of elapsedMs / repeats for batches at or above minimumBatchMs'},
        modalities,
      };
      results.replaceChildren(...cards);
      results.hidden = false;
      exportButton.disabled = false;
      saveButton.disabled = false;
      status.textContent = 'Benchmark complete. Values are milliseconds per model call.';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      document.removeEventListener('visibilitychange', noteVisibility);
      for (const control of replayControls) control.inert = false;
      device.disabled = false;
      run.disabled = false;
    }
  });

  exportButton.addEventListener('click', () => {
    if (!report) return;
    const stamp = report.measuredAt.replace(/[:.]/g, '-');
    downloadJson(report, `ubfc-device-benchmark-${stamp}.json`);
    status.textContent = 'Benchmark JSON prepared for download.';
  });

  saveButton.addEventListener('click', async () => {
    if (!report) return;
    const savedReport = report;
    saveButton.disabled = true;
    run.disabled = true;
    try {
      const response = await fetch('./results', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(savedReport)});
      const message = await response.json();
      if (!response.ok) throw new Error(message.error);
      status.textContent = 'Benchmark saved to the test computer.';
    } catch (error) {
      status.textContent = `${error.message} Download the JSON or try saving again.`;
      saveButton.disabled = false;
    } finally {
      run.disabled = false;
    }
  });
}

for (const id of data.participants) participant.add(new Option(id, id));
participant.addEventListener('change', selectSession);
missing.addEventListener('change', render);
for (const button of streamButtons) {
  button.addEventListener('click', () => {
    modality = button.dataset.modality;
    for (const option of streamButtons) option.setAttribute('aria-pressed', String(option === button));
    selectSession();
  });
}
play.addEventListener('click', () => {
  if (timer !== null) {
    stop();
  } else {
    if (index === windows().length - 1) index = 0;
    start();
  }
  render();
});
pace.addEventListener('change', () => {
  if (timer !== null) {
    stop();
    start();
  }
});
get('back').addEventListener('click', () => seek(index - 1));
get('next').addEventListener('click', () => seek(index + 1));
get('restart').addEventListener('click', () => seek(0));
get('export').addEventListener('click', exportSession);
selectSession();
if (data.modelPackage) initBenchmark(performance.now());
