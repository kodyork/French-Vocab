function thetaToVocab(theta) {
  // フランス語の語族基準（上限30,000語族想定）
  const vocab = 30000 / (1 + Math.exp(-0.85 * (theta - 1.25)));
  return Math.max(500, Math.round(vocab));
}
