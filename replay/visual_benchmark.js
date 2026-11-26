'use strict';

async function readVisualBundle(file, config) {
  const label = await file.slice(0, 8).text();
  if (label !== 'UBFCV1\r\n' || file.size < 12) throw new Error('Choose a .ubfcframes file built by the preparation script.');
  const footer = new DataView(await file.slice(-4).arrayBuffer());
  const metadataSize = footer.getUint32(0, true);
  const limit = file.size - 4 - metadataSize;
  if (metadataSize > 524288 || limit < 8) throw new Error('Invalid frame bundle metadata size.');
  const data = JSON.parse(await file.slice(limit, file.size - 4).text());
  if (data.version !== 1 || data.windowSeconds !== config.windowSeconds ||
      data.modelSha256 !== config.detectorModelSha256 || !Object.hasOwn(config.stream.models, data.participant)) {
    throw new Error('The frame bundle does not match the detector, window or participant.');
  }
  let position = 8;
  let previous = -1;
  const windowMs = config.windowSeconds * 1000;
  if (!Array.isArray(data.frames) || data.frames.length > 10000 || !data.frames.length ||
      !Number.isInteger(data.width) || !Number.isInteger(data.height) ||
      data.width < 1 || data.width > 4096 || data.height < 1 || data.height > 4096) {
    throw new Error('Invalid frame bundle dimensions or frame count.');
  }
  const frames = data.frames.map(([timestamp, end, size]) => {
    if (![timestamp, end, size].every(Number.isInteger) || timestamp <= previous || timestamp >= windowMs ||
        end <= timestamp || size < 0 || size > 2 * 1024 ** 2 || position + size > limit) {
      throw new Error('Invalid frame time, size or offset.');
    }
    const offset = position;
    previous = timestamp;
    position += size;
    return {timestamp, end, offset, size};
  });
  if (position !== limit) throw new Error('Frame data does not match the metadata.');
  return {...data, frames};
}

async function decodeJpeg(blob) {
  if (typeof createImageBitmap === 'function') return createImageBitmap(blob);
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function timingSummary(values) {
  const sorted = values.slice().sort((a, b) => a - b);
  if (!sorted.length) return {count: 0, medianMs: null, p95Ms: null};
  const index = (sorted.length - 1) * 0.95;
  const lower = Math.floor(index);
  return {count: sorted.length, medianMs: median(sorted),
    p95Ms: sorted[lower] + (sorted[Math.ceil(index)] - sorted[lower]) * (index - lower)};
}

function compareVisual(config, model, reference, measured) {
  if (!reference) return null;
  if (reference.quality !== 'ok' || measured.quality !== 'ok') {
    return {qualityMatches: reference.quality === measured.quality, referenceQuality: reference.quality};
  }
  const predicted = predictForest(config.stream, model, reference.features);
  return {qualityMatches: true, referenceQuality: reference.quality,
    featureDifferences: config.stream.features.map(({name}, index) =>
      ({name, reference: reference.features[index], browser: measured.features[index],
        absoluteDifference: Math.abs(reference.features[index] - measured.features[index])})),
    referencePrediction: predicted.prediction,
    labelMatches: predicted.prediction === measured.prediction,
    taskScoreDifference: Math.abs(predicted.taskScore - measured.taskScore)};
}

function visualQualityChecks(config) {
  const windowMs = config.windowSeconds * 1000;
  const geometry = {eye: 0.2, mouth: 0.15, shape: [[0, 0]]};
  const cases = {
    no_frames: [],
    partial_window: [[0, 100, true, geometry]],
    no_face: [[0, windowMs, false, null]],
    low_face_coverage: [[0, 100, true, geometry], [100, windowMs, false, null]],
    insufficient_geometry: [[0, 100, true, geometry], [300, windowMs, true, geometry]],
  };
  return Object.fromEntries(Object.entries(cases).map(([expected, observations]) => {
    const window = new VisualWindow(config.maxMotionGapMs);
    observations.forEach(frame => window.add(...frame));
    const outcome = window.summarize(windowMs);
    return [expected, outcome.quality === expected && outcome.features === undefined];
  }));
}

async function runVisualBenchmark(config, file, data, detector, controls) {
  const window = new VisualWindow(config.maxMotionGapMs);
  const decodeMs = [];
  const landmarkerAndGeometryMs = [];
  const start = performance.now();
  for (const [index, frame] of data.frames.entries()) {
    controls.checkVisible();
    if (frame.size) {
      const begin = performance.now();
      const image = await decodeJpeg(file.slice(frame.offset, frame.offset + frame.size, 'image/jpeg'));
      const loaded = performance.now();
      try {
        if (image.width !== data.width || image.height !== data.height) throw new Error('Unexpected frame dimensions.');
        const face = detector.detectForVideo(image, frame.timestamp).faceLandmarks[0];
        window.add(frame.timestamp, frame.end, Boolean(face), faceGeometry(face, data.width, data.height, config.stream.landmarks));
        decodeMs.push(loaded - begin);
        landmarkerAndGeometryMs.push(performance.now() - loaded);
      } finally {
        image.close?.();
      }
    } else {
      window.add(frame.timestamp, frame.end, false, null);
    }
    if (index % 25 === 0) {
      controls.progress(index + 1, data.frames.length);
      await new Promise(resolve => setTimeout(resolve, 0));
    }
  }
  controls.checkVisible();
  const finalize = performance.now();
  const outcome = window.summarize(config.windowSeconds * 1000);
  const model = config.stream.models[data.participant];
  if (outcome.quality === 'ok') Object.assign(outcome, predictForest(config.stream, model, outcome.features));
  const end = performance.now();
  const python = data.pythonReference;
  const original = config.reference[data.participant].find(item => item.task === data.task && item.start === data.startSeconds);
  return {
    outcome, modelId: model.id, fullWindowMs: end - start, finalizeAndPredictMs: end - finalize,
    frameDecode: timingSummary(decodeMs), frameLandmarksAndGeometry: timingSummary(landmarkerAndGeometryMs),
    sameFramesPython: compareVisual(config, model, {
      quality: python.quality_status, features: config.stream.features.map(({name}) => python[name]),
    }, outcome),
    originalAviReference: compareVisual(config, model, original, outcome),
    qualityChecks: visualQualityChecks(config),
  };
}

function initVisualBenchmark() {
  const get = id => document.getElementById(id);
  const config = JSON.parse(get('visual-data').textContent);
  const input = get('visual-file');
  const device = get('visual-device');
  const run = get('visual-run');
  const download = get('visual-export');
  const status = get('visual-status');
  const panel = get('visual-results');
  let report;

  function card(title, lines) {
    const article = document.createElement('article');
    article.className = 'benchmark-result';
    const heading = document.createElement('h3');
    heading.textContent = title;
    article.append(heading);
    for (const line of lines) {
      const text = document.createElement('p');
      text.textContent = line;
      article.append(text);
    }
    return article;
  }

  input.addEventListener('change', () => {
    run.disabled = !input.files.length;
    report = null;
    download.disabled = true;
    panel.hidden = true;
    status.textContent = '';
  });

  run.addEventListener('click', async () => {
    const file = input.files[0];
    if (!file) return;
    input.disabled = device.disabled = run.disabled = download.disabled = true;
    panel.hidden = true;
    report = null;
    let detector;
    let wasHidden = document.hidden;
    const noteVisibility = () => { wasHidden ||= document.hidden; };
    document.addEventListener('visibilitychange', noteVisibility);
    try {
      status.textContent = 'Checking the frame bundle…';
      const bundle = await readVisualBundle(file, config);
      status.textContent = 'Loading local MediaPipe assets…';
      const loadStart = performance.now();
      const assets = new URL('./assets/', location.href);
      const {FaceLandmarker, FilesetResolver} = await import(new URL('vision_bundle.mjs', assets));
      const fileset = await FilesetResolver.forVisionTasks(assets.href.replace(/\/$/, ''));
      detector = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {modelAssetPath: new URL('face_landmarker.task', assets).href, delegate: 'CPU'},
        runningMode: 'VIDEO', numFaces: 1,
      });
      const modelLoadingMs = performance.now() - loadStart;
      const result = await runVisualBenchmark(config, file, bundle, detector, {
        checkVisible: () => {
          if (wasHidden || document.hidden) throw new Error('The page went into the background. Run the benchmark again.');
        },
        progress: (done, total) => { status.textContent = 'Processed ' + done + '/' + total + ' frames…'; },
      });
      report = {version: 1, mode: 'ubfc_visual_processing_benchmark', measuredAt: new Date().toISOString(),
        deviceDescription: device.value.trim() || null, browser: {userAgent: navigator.userAgent, protocol: location.protocol},
        windowSeconds: config.windowSeconds, input: {file: file.name, participant: bundle.participant,
          task: bundle.task, startSeconds: bundle.startSeconds, width: bundle.width, height: bundle.height},
        detector: {runtimeVersion: config.runtimeVersion, modelSha256: config.detectorModelSha256, delegate: 'CPU'},
        modelPackage: config.modelPackage, baseline: config.baseline, modelLoadingMs, ...result};
      const ms = value => value === null ? 'Unavailable' : value.toFixed(2) + ' ms';
      const stats = timing => 'Median ' + ms(timing.medianMs) + ' · P95 ' + ms(timing.p95Ms);
      const {outcome, sameFramesPython, qualityChecks} = result;
      const prediction = outcome.quality === 'ok' ? (outcome.prediction === 0 ? 'Rest' : 'Speech or arithmetic') : 'Prediction withheld';
      const featureLines = sameFramesPython?.featureDifferences?.map(item => item.name + ' difference ' + item.absoluteDifference.toExponential(3)) ?? [];
      get('visual-metrics').replaceChildren(
        card('Whole window', [ms(result.fullWindowMs), 'Landmarker load ' + ms(modelLoadingMs),
          'Finalize and predict ' + ms(result.finalizeAndPredictMs)]),
        card('Per frame', ['JPEG decode · ' + stats(result.frameDecode),
          'Landmarks and geometry · ' + stats(result.frameLandmarksAndGeometry)]),
        card('Prediction and quality', [prediction, outcome.quality, outcome.faceFrames + '/' + outcome.decodedFrames + ' frames with a face',
          Object.values(qualityChecks).filter(Boolean).length + '/5 quality checks passed']),
        card('Same-frame Python comparison', [
          sameFramesPython.qualityMatches ? 'Quality status matches' : 'Quality status differs',
          ...(sameFramesPython.labelMatches === undefined ? [] : [
            sameFramesPython.labelMatches ? 'Classification matches' : 'Classification differs',
            'Score difference ' + sameFramesPython.taskScoreDifference.toExponential(3),
          ]), ...featureLines]),
      );
      panel.hidden = false;
      download.disabled = false;
      status.textContent = 'Visual benchmark complete.';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      document.removeEventListener('visibilitychange', noteVisibility);
      input.disabled = device.disabled = run.disabled = false;
      detector?.close();
    }
  });

  download.addEventListener('click', () => {
    if (!report) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2) + '\n'], {type: 'application/json'}));
    link.download = 'ubfc-visual-benchmark-' + report.measuredAt.replace(/[:.]/g, '-') + '.json';
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    status.textContent = 'Benchmark JSON prepared for download.';
  });
}

if (typeof document !== 'undefined') initVisualBenchmark();
