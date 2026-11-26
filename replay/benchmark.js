'use strict';

const BENCHMARK_ROUNDS = 3;
const MINIMUM_BATCH_MS = 8;
const MAX_BATCH_REPEATS = 16384;

function measureRepeated(calculate, clock) {
  let repeats = 1;
  let elapsedMs;
  let result;
  do {
    const start = clock();
    for (let attempt = 0; attempt < repeats; attempt++) {
      result = calculate();
    }
    elapsedMs = clock() - start;
    if (elapsedMs >= MINIMUM_BATCH_MS || repeats === MAX_BATCH_REPEATS) break;
    repeats *= 2;
  } while (true);
  return {result, elapsedMs, repeats, msPerInference: elapsedMs / repeats};
}

function summarizeBenchmark(samples) {
  const durations = samples.filter(sample => sample.elapsedMs >= MINIMUM_BATCH_MS)
    .map(sample => sample.msPerInference).sort((a, b) => a - b);
  function quantile(fraction) {
    if (!durations.length) return null;
    const position = fraction * (durations.length - 1);
    const lower = Math.floor(position);
    return durations[lower] + (durations[Math.ceil(position)] - durations[lower]) * (position - lower);
  }
  return {
    batchCount: samples.length,
    timedBatchCount: durations.length,
    medianMs: quantile(0.5),
    p95Ms: quantile(0.95),
  };
}

async function benchmarkReplay(data, {clock, pause, checkVisible, onProgress}) {
  const workloads = Object.entries(data.modalities).map(([modality, sessions]) => {
    const stream = data.modelPackage.modalities[modality];
    const cases = Object.entries(sessions).flatMap(([participant, windows]) =>
      windows.filter(window => window.quality === 'ok').map(window => ({model: stream.models[participant], window})),
    );
    return {modality, stream, cases};
  });
  const total = workloads.reduce((sum, work) => sum + work.cases.length, 0) * BENCHMARK_ROUNDS;
  const tolerance = data.modelPackage.absolute_score_tolerance;
  const modalities = {};
  let completed = 0;
  for (const {modality, stream, cases} of workloads) {
    checkVisible();
    // Run every model and input once before collecting timing samples.
    for (const {model, window} of cases) predictForest(stream, model, window.features);
    const samples = [];
    let mismatchCount = 0;
    let maxScoreDifference = 0;
    for (let round = 0; round < BENCHMARK_ROUNDS; round++) {
      for (const [index, {model, window}] of cases.entries()) {
        if (completed % 3 === 0) {
          onProgress(completed, total);
          await pause();
          checkVisible();
        }
        const {result, ...timing} = measureRepeated(() => predictForest(stream, model, window.features), clock);
        const difference = Math.abs(result.taskScore - window.explanation.taskScore);
        if (difference > tolerance || result.prediction !== window.explanation.prediction) mismatchCount++;
        maxScoreDifference = Math.max(maxScoreDifference, difference);
        samples.push({round: round + 1, window: index + 1, ...timing});
        completed++;
      }
    }
    modalities[modality] = {windowCount: cases.length, mismatchCount, maxScoreDifference,
      ...summarizeBenchmark(samples), samples};
  }
  await pause();
  checkVisible();
  onProgress(completed, total);
  return modalities;
}
