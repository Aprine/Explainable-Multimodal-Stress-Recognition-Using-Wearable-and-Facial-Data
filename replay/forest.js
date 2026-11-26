'use strict';

function predictForest(stream, model, values) {
  if (values.length !== stream.features.length || !values.every(Number.isFinite)) {
    throw new Error('The input does not match the model feature vector.');
  }
  // scikit-learn casts inputs to float32 and compares them with float64 thresholds.
  const input = values.map(Math.fround);
  if (!input.every(Number.isFinite)) throw new Error('The feature vector exceeds float32 range.');
  let rest = 0;
  let task = 0;
  for (const tree of model.trees) {
    let node = tree[0];
    while (node.length === 4) {
      const [feature, threshold, left, right] = node;
      node = tree[input[feature] <= threshold ? left : right];
    }
    rest += node[0];
    task += node[1];
  }
  // The saved class order assigns ties to class 0.
  return {prediction: task > rest ? 1 : 0, taskScore: task / model.trees.length};
}

function compareForest(packageData, modality, participantId, window) {
  const stream = packageData.modalities[modality];
  const model = stream.models[participantId];
  const result = predictForest(stream, model, window.features);
  const difference = Math.abs(result.taskScore - window.explanation.taskScore);
  return {
    modelId: model.id,
    ...result,
    difference,
    matches: result.prediction === window.explanation.prediction && difference <= packageData.absolute_score_tolerance,
  };
}

if (typeof module !== 'undefined') module.exports = {predictForest, compareForest};
