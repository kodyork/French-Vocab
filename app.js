// ==========================================
// LEXICAL X-RAY v3.0 — French IRT Engine & Diagnostics
// ==========================================

const CONFIG = {
  maxQuestions: 60,
  minQuestionsForEarlyStop: 26,
  seStopThreshold: 0.25,
  thetaMin: -3.5,
  thetaMax: 3.8,
  thetaStep: 0.06,
  pseudoRatio: 0.16,
  verifyTriggers: [16, 32, 48],
  maxVerifyCount: 3,
  fastRtMs: 260,
  slowRtMs: 14000
};

const CATEGORY_META = {
  academic: { label: "学術・抽象", color: "#5ce1e6" },
  business: { label: "ビジネス・経済", color: "#7aa2ff" },
  literary: { label: "文学・修辞", color: "#c084fc" },
  slang:    { label: "口語・スラング", color: "#34d399" },
  archaic:  { label: "古語・古典", color: "#fbbf24" }
};

const THETA_GRID = [];
for (let t = CONFIG.thetaMin; t <= CONFIG.thetaMax + 1e-9; t += CONFIG.thetaStep) {
  THETA_GRID.push(Number(t.toFixed(4)));
}

let state = {};

function createInitialState() {
  const prior = THETA_GRID.map((theta) => {
    const z = theta / 1.35;
    return Math.exp(-0.5 * z * z);
  });
  normalizeInPlace(prior);

  return {
    questionIndex: 0,
    askedIds: new Set(),
    usedPseudo: new Set(),
    verifiedWords: new Set(),
    pendingVerifyQueue: [],
    currentItem: null,
    currentVerifyItem: null,
    questionStartTime: 0,
    posterior: prior,
    history: [],
    thetaHistory: [],
    verifyResults: [],
    pseudoEncounters: 0,
    pseudoFalseAlarms: 0,
    realHits: 0,
    realMisses: 0,
    isFinished: false,
    finalVocab: 0,
    ciLow: 0,
    ciHigh: 0,
    thetaMean: 0,
    thetaSD: 1
  };
}

function normalizeInPlace(arr) {
  const sum = arr.reduce((a, b) => a + b, 0);
  if (sum <= 0 || !Number.isFinite(sum)) {
    const uni = 1 / arr.length;
    for (let i = 0; i < arr.length; i++) arr[i] = uni;
    return;
  }
  for (let i = 0; i < arr.length; i++) arr[i] /= sum;
}

function prob2PL(theta, a, b) {
  return 1 / (1 + Math.exp(-a * (theta - b)));
}

function computePosteriorStats(posterior) {
  let mean = 0;
  for (let i = 0; i < THETA_GRID.length; i++) {
    mean += THETA_GRID[i] * posterior[i];
  }
  let variance = 0;
  for (let i = 0; i < THETA_GRID.length; i++) {
    const diff = THETA_GRID[i] - mean;
    variance += diff * diff * posterior[i];
  }
  const sd = Math.sqrt(Math.max(1e-6, variance));
  return { mean, sd };
}

function thetaToVocab(theta) {
  // フランス語族基準（上限30,000語族想定）
  const vocab = 30000 / (1 + Math.exp(-0.85 * (theta - 1.25)));
  return Math.max(500, Math.round(vocab));
}

function normalCDF(x) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp(-0.5 * x * x);
  const p =
    d *
    t *
    (0.3193815 +
      t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x >= 0 ? 1 - p : p;
}

function normalInvCDF(p) {
  const clamped = Math.min(0.999, Math.max(0.001, p));
  const a = [-39.6968302866538, 220.946098424521, -275.928510446969, 138.357751867269, -30.6647980661472, 2.50662827745924];
  const b = [-54.4760987982241, 161.585836858041, -155.698979859887, 66.8013118877197, -13.2806815528857];
  const c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184, -2.54973253934373, 4.37466414146497, 2.93816398269878];
  const d = [0.00778469570904146, 0.32246712907004, 2.44513413714299, 3.75440866190742];
  const plow = 0.02425;
  const phigh = 1 - plow;

  if (clamped < plow) {
    const q = Math.sqrt(-2 * Math.log(clamped));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (clamped > phigh) {
    const q = Math.sqrt(-2 * Math.log(1 - clamped));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const q = clamped - 0.5;
  const r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

// DOM要素参照
const views = {
  intro: document.getElementById("view-intro"),
  test: document.getElementById("view-test"),
  result: document.getElementById("view-result")
};

const els = {
  btnStart: document.getElementById("btn-start"),
  progressText: document.getElementById("progress-text"),
  phaseText: document.getElementById("phase-text"),
  precisionText: document.getElementById("precision-text"),
  progressFill: document.getElementById("progress-fill"),
  cardNormal: document.getElementById("card-normal"),
  cardVerify: document.getElementById("card-verify"),
  currentWord: document.getElementById("current-word"),
  btnYes: document.getElementById("btn-yes"),
  btnNo: document.getElementById("btn-no"),
  btnUndo: document.getElementById("btn-undo"),
  verifyWord: document.getElementById("verify-word"),
  verifyOptions: document.getElementById("verify-options"),
  finalVocab: document.getElementById("final-vocab"),
  vocabCiText: document.getElementById("vocab-ci-text"),
  vocabLemmaText: document.getElementById("vocab-lemma-text"),
  cefrBadge: document.getElementById("cefr-badge"),
  archetypeTitle: document.getElementById("archetype-title"),
  archetypeDesc: document.getElementById("archetype-desc"),
  qualityBadge: document.getElementById("quality-badge"),
  qualityNote: document.getElementById("quality-note"),
  metricCi: document.getElementById("metric-ci"),
  metricSe: document.getElementById("metric-se"),
  metricTrap: document.getElementById("metric-trap"),
  metricDprime: document.getElementById("metric-dprime"),
  metricVerify: document.getElementById("metric-verify"),
  metricBias: document.getElementById("metric-bias"),
  metricRt: document.getElementById("metric-rt"),
  metricSpeedFlag: document.getElementById("metric-speed-flag"),
  levelHeatmap: document.getElementById("level-heatmap"),
  authorsList: document.getElementById("authors-list"),
  boostSlider: document.getElementById("boost-slider"),
  boostVal: document.getElementById("boost-val"),
  readingPassage: document.getElementById("reading-passage"),
  weakWordsList: document.getElementById("weak-words-list"),
  btnSaveImage: document.getElementById("btn-save-image"),
  btnCopyShare: document.getElementById("btn-copy-share"),
  btnDownloadCsv: document.getElementById("btn-download-csv"),
  btnRetry: document.getElementById("btn-retry"),
  radarCanvas: document.getElementById("radar-canvas"),
  curveCanvas: document.getElementById("curve-canvas"),
  shareCanvas: document.getElementById("share-canvas")
};

function switchView(name) {
  Object.values(views).forEach((v) => v.classList.remove("active"));
  views[name].classList.add("active");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function startTest() {
  state = createInitialState();
  switchView("test");
  nextQuestion();
}

function selectNextItem() {
  const { mean: thetaEst } = computePosteriorStats(state.posterior);
  const shouldInjectPseudo =
    state.questionIndex >= 4 &&
    state.pseudoEncounters < 10 &&
    Math.random() < CONFIG.pseudoRatio;

  if (shouldInjectPseudo) {
    const candidates = PSEUDO_WORDS.filter((w) => !state.usedPseudo.has(w));
    if (candidates.length > 0) {
      const word = candidates[Math.floor(Math.random() * candidates.length)];
      state.usedPseudo.add(word);
      return {
        isPseudo: true,
        word,
        level: Math.max(4, Math.min(11, Math.round((thetaEst + 3.5) * 1.6))),
        b: thetaEst + (Math.random() * 0.8 - 0.4),
        a: 1.5,
        category: "pseudo",
        meaning: "存在しない擬似語（トラップ）"
      };
    }
  }

  const categories = Object.keys(CATEGORY_META);
  const targetCat = categories[state.questionIndex % categories.length];

  let pool = VOCAB_DB.filter(
    (item) => !state.askedIds.has(item.word) && item.category === targetCat
  );
  if (pool.length < 8) {
    pool = VOCAB_DB.filter((item) => !state.askedIds.has(item.word));
  }

  const jitter = state.questionIndex < 5 ? 1.15 : 0.45;
  const targetB = thetaEst + (Math.random() * 2 - 1) * jitter;

  pool.sort((a, b) => Math.abs(a.b - targetB) - Math.abs(b.b - targetB));
  const topSlice = pool.slice(0, Math.min(8, pool.length));
  const chosen = topSlice[Math.floor(Math.random() * topSlice.length)];

  state.askedIds.add(chosen.word);
  return { ...chosen, isPseudo: false };
}

function nextQuestion() {
  if (state.pendingVerifyQueue.length > 0) {
    const vItem = state.pendingVerifyQueue.shift();
    renderVerifyCard(vItem);
    return;
  }

  const stats = computePosteriorStats(state.posterior);
  const reachedMax = state.questionIndex >= CONFIG.maxQuestions;
  const convergedEarly =
    state.questionIndex >= CONFIG.minQuestionsForEarlyStop &&
    stats.sd <= CONFIG.seStopThreshold &&
    state.pseudoEncounters >= 4;

  if (reachedMax || convergedEarly) {
    finishTest();
    return;
  }

  const item = selectNextItem();
  state.currentItem = item;
  state.currentVerifyItem = null;

  els.cardVerify.classList.add("hidden");
  els.cardNormal.classList.remove("hidden");

  els.currentWord.textContent = item.word;
  els.progressText.textContent = `${state.questionIndex + 1} / ${CONFIG.maxQuestions}`;

  if (state.questionIndex < 8) {
    els.phaseText.textContent = "Calibration";
  } else if (stats.sd > 0.36) {
    els.phaseText.textContent = "Adaptive IRT";
  } else {
    els.phaseText.textContent = "Precision Lock";
  }

  const approxCi = Math.round((thetaToVocab(stats.mean + stats.sd) - thetaToVocab(stats.mean - stats.sd)) / 2);
  els.precisionText.textContent = `±${approxCi}`;
  els.progressFill.style.width = `${(state.questionIndex / CONFIG.maxQuestions) * 100}%`;

  els.btnUndo.disabled = state.history.length === 0;
  state.questionStartTime = performance.now();
}

function recordAnswer(known) {
  if (!state.currentItem || state.isFinished) return;

  const rt = Math.max(50, Math.round(performance.now() - state.questionStartTime));
  const item = state.currentItem;
  const prevPosterior = [...state.posterior];

  const entry = {
    qNum: state.questionIndex + 1,
    word: item.word,
    isPseudo: item.isPseudo,
    category: item.category,
    level: item.level,
    b: item.b,
    a: item.a,
    meaning: item.meaning || "",
    known,
    rt,
    prevPosterior
  };

  if (item.isPseudo) {
    state.pseudoEncounters += 1;
    if (known) state.pseudoFalseAlarms += 1;
  } else {
    if (known) state.realHits += 1;
    else state.realMisses += 1;

    const slip = 0.03;
    const guess = 0.02;
    for (let i = 0; i < THETA_GRID.length; i++) {
      const pRaw = prob2PL(THETA_GRID[i], item.a, item.b);
      const pAdjusted = guess + (1 - slip - guess) * pRaw;
      const likelihood = known ? pAdjusted : 1 - pAdjusted;
      state.posterior[i] *= likelihood;
    }
    normalizeInPlace(state.posterior);
  }

  const postStats = computePosteriorStats(state.posterior);
  entry.thetaAfter = postStats.mean;
  entry.seAfter = postStats.sd;

  state.history.push(entry);
  state.thetaHistory.push({
    q: entry.qNum,
    theta: postStats.mean,
    se: postStats.sd
  });
  state.questionIndex += 1;

  const verifyCountSoFar = state.verifyResults.length + state.pendingVerifyQueue.length;
  if (
    known &&
    !item.isPseudo &&
    item.meaning &&
    !state.verifiedWords.has(item.word) &&
    verifyCountSoFar < CONFIG.maxVerifyCount &&
    CONFIG.verifyTriggers.some((trig) => state.questionIndex >= trig)
  ) {
    state.verifiedWords.add(item.word);
    state.pendingVerifyQueue.push(item);
  }

  nextQuestion();
}

function undoLastAnswer() {
  if (state.history.length === 0 || state.isFinished) return;
  const last = state.history.pop();
  state.posterior = last.prevPosterior;
  state.thetaHistory.pop();
  state.questionIndex = Math.max(0, state.questionIndex - 1);

  if (last.isPseudo) {
    state.pseudoEncounters = Math.max(0, state.pseudoEncounters - 1);
    if (last.known) state.pseudoFalseAlarms = Math.max(0, state.pseudoFalseAlarms - 1);
  } else {
    if (last.known) state.realHits = Math.max(0, state.realHits - 1);
    else state.realMisses = Math.max(0, state.realMisses - 1);
    state.askedIds.delete(last.word);
  }

  state.pendingVerifyQueue = state.pendingVerifyQueue.filter((v) => v.word !== last.word);
  nextQuestion();
}

function renderVerifyCard(targetItem) {
  state.currentVerifyItem = targetItem;
  els.cardNormal.classList.add("hidden");
  els.cardVerify.classList.remove("hidden");
  els.verifyWord.textContent = targetItem.word;

  const distractorsPool = VOCAB_DB.filter(
    (w) => w.meaning && w.word !== targetItem.word && w.meaning !== targetItem.meaning
  );
  const shuffledDistractors = [...distractorsPool].sort(() => Math.random() - 0.5).slice(0, 3);

  const options = [
    { text: targetItem.meaning, correct: true },
    ...shuffledDistractors.map((d) => ({ text: d.meaning, correct: false }))
  ].sort(() => Math.random() - 0.5);

  els.verifyOptions.innerHTML = "";
  options.forEach((opt) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "verify-option-btn";
    btn.textContent = opt.text;
    btn.addEventListener("click", () => {
      state.verifyResults.push({
        word: targetItem.word,
        correct: opt.correct
      });
      nextQuestion();
    });
    els.verifyOptions.appendChild(btn);
  });
}

function finishTest() {
  state.isFinished = true;
  els.progressFill.style.width = "100%";

  const stats = computePosteriorStats(state.posterior);
  const totalReal = Math.max(1, state.realHits + state.realMisses);
  const hitRate = Math.min(0.99, Math.max(0.01, state.realHits / totalReal));

  const totalPseudo = Math.max(1, state.pseudoEncounters);
  const falseAlarmRateRaw = state.pseudoFalseAlarms / totalPseudo;
  const faRate = Math.min(0.99, Math.max(0.01, falseAlarmRateRaw));

  const zHit = normalInvCDF(hitRate);
  const zFA = normalInvCDF(faRate);
  const dPrime = Number((zHit - zFA).toFixed(2));

  const penaltyFactor = Math.max(0.55, 1 - falseAlarmRateRaw * 0.85);

  const verifyTotal = state.verifyResults.length;
  const verifyCorrect = state.verifyResults.filter((r) => r.correct).length;
  const verifyAccuracy = verifyTotal > 0 ? verifyCorrect / verifyTotal : 0.75;
  const verifyFactor = verifyTotal > 0 ? 0.82 + verifyAccuracy * 0.23 : 1.0;

  const adjustedTheta = stats.mean * penaltyFactor * verifyFactor;
  const rawVocab = thetaToVocab(adjustedTheta);
  const ciLow = thetaToVocab(adjustedTheta - 1.96 * stats.sd);
  const ciHigh = thetaToVocab(adjustedTheta + 1.96 * stats.sd);

  state.thetaMean = adjustedTheta;
  state.thetaSD = stats.sd;
  state.finalVocab = rawVocab;
  state.ciLow = ciLow;
  state.ciHigh = ciHigh;

  renderResults({
    hitRate,
    falseAlarmRateRaw,
    dPrime,
    verifyCorrect,
    verifyTotal,
    verifyAccuracy
  });

  switchView("result");
}

function getCefrLabel(vocab) {
  if (vocab < 2000) return "CEFR A2 (基礎段階)";
  if (vocab < 4500) return "CEFR B1 (自立段階)";
  if (vocab < 8000) return "CEFR B2 (実務・準上級)";
  if (vocab < 13500) return "CEFR C1 (上級・プロフェッショナル)";
  return "CEFR C2 (熟達者・ネイティブ上位層)";
}

function computeCategoryScores() {
  const scores = {};
  Object.keys(CATEGORY_META).forEach((cat) => {
    const items = state.history.filter((h) => !h.isPseudo && h.category === cat);
    if (items.length === 0) {
      scores[cat] = Math.min(95, Math.round((state.finalVocab / 25000) * 75));
      return;
    }
    let weightedSum = 0;
    let weightTotal = 0;
    items.forEach((it) => {
      const expected = prob2PL(state.thetaMean, it.a, it.b);
      const actual = it.known ? 1 : 0;
      const normalized = Math.max(0, Math.min(1, 0.5 + (actual - expected) * 0.7 + (it.known ? 0.25 : -0.25)));
      weightedSum += normalized * 100;
      weightTotal += 1;
    });
    scores[cat] = Math.round(weightedSum / weightTotal);
  });
  return scores;
}

function renderArchetype(catScores) {
  const entries = Object.entries(catScores).sort((a, b) => b[1] - a[1]);
  const topCat = entries[0][0];
  const spread = entries[0][1] - entries[entries.length - 1][1];

  let title = "Balanced Polymath（全領域バランス型）";
  let desc = "日常・ビジネス・文学の語彙が偏りなく定着しており、初見のフランス語記事や評論にも柔軟に対応できます。";

  if (spread < 12 && state.finalVocab >= 11000) {
    title = "Lexical Sovereign（万能型・熟達者）";
    desc = "全カテゴリで極めて高い水準に到達。フランス語の含意・比喩・専門用語まで射程に収めています。";
  } else if (topCat === "academic") {
    title = "Academic Architect（学術・抽象語彙特化型）";
    desc = "ラテン語・ギリシャ語由来の抽象語彙や論文・評論表現に強く、知的な文脈で真価を発揮します。";
  } else if (topCat === "business") {
    title = "Corporate Strategist（実務・経済語彙特化型）";
    desc = "交渉・金融・政策・メディア領域の語彙が豊富。ビジネス文書や国際ニュースの読解に優れます。";
  } else if (topCat === "literary") {
    title = "Literary Stylist（文学・修辞感覚型）";
    desc = "情景描写や感情のグラデーションを捉える語彙が突出。小説やエッセイの機微を味わう力があります。";
  } else if (topCat === "slang") {
    title = "Street Decoder（口語・現代感覚型）";
    desc = "生きた会話・SNS・現代カルチャーの語彙に強く、ネイティブのテンポに素早く順応します。";
  } else if (topCat === "archaic") {
    title = "Archive Antiquarian（古典・古語探求型）";
    desc = "歴史的文脈や古典作品に現れる重厚な語彙を保持。独特の知的好奇心と射程を持っています。";
  }

  els.cefrBadge.textContent = getCefrLabel(state.finalVocab);
  els.archetypeTitle.textContent = title;
  els.archetypeDesc.textContent = desc;
}

function renderQualityAudit({ falseAlarmRateRaw, dPrime, verifyCorrect, verifyTotal, verifyAccuracy }) {
  const rts = state.history.map((h) => h.rt).sort((a, b) => a - b);
  const medianRt = rts.length ? rts[Math.floor(rts.length / 2)] : 0;
  const tooFastCount = state.history.filter((h) => h.rt < CONFIG.fastRtMs).length;
  const fastRatio = state.history.length ? tooFastCount / state.history.length : 0;

  let grade = "A+";
  let note = "擬似語トラップの回避・反応速度・意味検証のすべてが高水準で、推定値の信頼性は極めて高いです。";

  if (falseAlarmRateRaw >= 0.35 || (verifyTotal > 0 && verifyAccuracy < 0.4)) {
    grade = "C (要再検)";
    note = "過大申告または推測回答が多く検出されたため、信号検出理論（d'）に基づく下方補正を強く適用しました。";
  } else if (fastRatio >= 0.35) {
    grade = "B- (高速回答)";
    note = "反射的な連続回答が観測されました。次回は1秒ほど意味を思い浮かべてから回答すると精度が上がります。";
  } else if (falseAlarmRateRaw >= 0.18 || dPrime < 1.2) {
    grade = "B+ (補正適用)";
    note = "一部の擬似語に反応したため、虚報率ペナルティを反映した保守的な推定値を表示しています。";
  }

  els.qualityBadge.textContent = `${grade} 信頼度`;
  els.qualityNote.textContent = note;

  const ciHalf = Math.round((state.ciHigh - state.ciLow) / 2);
  els.metricCi.textContent = `±${ciHalf.toLocaleString()} words`;
  els.metricSe.textContent = `SE = ${state.thetaSD.toFixed(2)} θ`;

  els.metricTrap.textContent = `${Math.round((1 - falseAlarmRateRaw) * 100)}% 回避`;
  els.metricDprime.textContent = `d' = ${dPrime.toFixed(2)} (FA ${Math.round(falseAlarmRateRaw * 100)}%)`;

  if (verifyTotal > 0) {
    els.metricVerify.textContent = `${verifyCorrect} / ${verifyTotal} 正解`;
    const biasLabel = verifyAccuracy >= 0.67 ? "低め（誠実）" : "やや高め";
    els.metricBias.textContent = `過信バイアス: ${biasLabel}`;
  } else {
    els.metricVerify.textContent = "対象なし";
    els.metricBias.textContent = "過信バイアス: 未計測";
  }

  els.metricRt.textContent = `${(medianRt / 1000).toFixed(2)}s`;
  els.metricSpeedFlag.textContent =
    fastRatio >= 0.35 ? "高速回答リスクあり" : medianRt > CONFIG.slowRtMs ? "熟考型レンジ" : "正常レンジ";
}

function renderLevelHeatmap() {
  els.levelHeatmap.innerHTML = "";
  for (let lv = 1; lv <= 12; lv++) {
    const items = state.history.filter((h) => !h.isPseudo && h.level === lv);
    const yesCount = items.filter((i) => i.known).length;
    const rate = items.length ? Math.round((yesCount / items.length) * 100) : null;

    const cell = document.createElement("div");
    cell.className = "heat-cell";
    const alpha = rate === null ? 0.06 : 0.12 + (rate / 100) * 0.68;
    cell.style.background =
      rate === null
        ? "rgba(255,255,255,0.03)"
        : `linear-gradient(180deg, rgba(92,225,230,${alpha}), rgba(122,162,255,${alpha * 0.7}))`;

    cell.innerHTML = `
      <span class="lv">Lv.${lv}</span>
      <strong class="rate">${rate === null ? "—" : `${rate}%`}</strong>
      <span class="cnt">${items.length}問</span>
    `;
    els.levelHeatmap.appendChild(cell);
  }
}

function renderAuthors(catScores) {
  els.authorsList.innerHTML = "";
  AUTHORS_DB.forEach((author) => {
    const vocabRatio = state.finalVocab / author.targetVocab;
    const catBonus = ((catScores[author.favCategory] || 50) - 50) * 0.002;
    const fitPct = Math.max(12, Math.min(99, Math.round((vocabRatio + catBonus) * 82)));

    const row = document.createElement("div");
    row.className = "author-row";
    row.innerHTML = `
      <div class="author-meta">
        <strong>${author.name}</strong>
        <span>${author.work} · 目安 ${author.targetVocab.toLocaleString()}語</span>
        <p>${author.note}</p>
      </div>
      <div class="author-fit">
        <div class="fit-bar"><i style="width:${fitPct}%"></i></div>
        <strong>${fitPct}%</strong>
      </div>
    `;
    els.authorsList.appendChild(row);
  });
}

function renderReadingSimulation(boostWords = 0) {
  const effectiveVocab = state.finalVocab + boostWords;
  els.boostVal.textContent = `+${boostWords.toLocaleString()} words`;

  const passage =
    READING_PASSAGES.find((p) => effectiveVocab <= p.maxVocab) ||
    READING_PASSAGES[READING_PASSAGES.length - 1];

  els.readingPassage.innerHTML = passage.segments
    .map((seg) => {
      if (!seg.isFog) return escapeHtml(seg.text);
      const unlocked = effectiveVocab >= state.finalVocab + seg.boostNeeded;
      if (unlocked) {
        return `<span class="fog-clear" title="意味: ${escapeHtml(seg.meaning)}">${escapeHtml(seg.text)}</span>`;
      }
      const needMore = Math.max(500, seg.boostNeeded - boostWords);
      return `<span class="fog-word" title="あと約+${needMore}語で理解圏">+${seg.boostNeeded}語で解放 · ${escapeHtml(seg.text)}</span>`;
    })
    .join("");
}

function renderWeakWords() {
  const candidates = state.history
    .filter((h) => !h.isPseudo && !h.known)
    .sort((a, b) => Math.abs(a.b - state.thetaMean) - Math.abs(b.b - state.thetaMean))
    .slice(0, 8);

  els.weakWordsList.innerHTML = "";
  if (candidates.length === 0) {
    els.weakWordsList.innerHTML = `<p class="hint-text">境界ゾーンの未習得語は検出されませんでした。</p>`;
    return;
  }

  candidates.forEach((item) => {
    const card = document.createElement("div");
    card.className = "weak-card";
    card.innerHTML = `
      <div class="weak-top">
        <strong>${escapeHtml(item.word)}</strong>
        <span>Lv.${item.level}</span>
      </div>
      <p>${escapeHtml(item.meaning || `${CATEGORY_META[item.category]?.label || ""}領域の語彙`)}</p>
    `;
    els.weakWordsList.appendChild(card);
  });
}

function drawRadarChart(catScores) {
  const canvas = els.radarCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h / 2 + 8;
  const radius = Math.min(w, h) * 0.34;
  const keys = Object.keys(CATEGORY_META);
  const n = keys.length;

  ctx.strokeStyle = "rgba(255,255,255,0.12)";
  ctx.lineWidth = 1;
  for (let ring = 1; ring <= 4; ring++) {
    const r = (radius * ring) / 4;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const angle = (Math.PI * 2 * i) / n - Math.PI / 2;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(238,242,255,0.85)";
  ctx.font = "12px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  const pts = [];
  keys.forEach((k, i) => {
    const angle = (Math.PI * 2 * i) / n - Math.PI / 2;
    const lx = cx + Math.cos(angle) * (radius + 32);
    const ly = cy + Math.sin(angle) * (radius + 24);
    ctx.fillText(CATEGORY_META[k].label, lx, ly);

    const val = Math.max(8, Math.min(100, catScores[k] || 50)) / 100;
    pts.push({
      x: cx + Math.cos(angle) * radius * val,
      y: cy + Math.sin(angle) * radius * val
    });
  });

  ctx.beginPath();
  pts.forEach((p, idx) => {
    if (idx === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  });
  ctx.closePath();
  ctx.fillStyle = "rgba(92,225,230,0.28)";
  ctx.fill();
  ctx.strokeStyle = "#5ce1e6";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function drawConvergenceCurve() {
  const canvas = els.curveCanvas;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const data = state.thetaHistory;
  if (!data.length) return;

  const pad = { l: 42, r: 18, t: 18, b: 32 };
  const plotW = w - pad.l - pad.r;
  const plotH = h - pad.t - pad.b;

  const mapX = (idx) => pad.l + (idx / Math.max(1, data.length - 1)) * plotW;
  const mapY = (theta) => {
    const clamped = Math.max(-3.5, Math.min(3.5, theta));
    return pad.t + ((3.5 - clamped) / 7) * plotH;
  };

  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.lineWidth = 1;
  [-2, 0, 2].forEach((t) => {
    const y = mapY(t);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillStyle = "rgba(155,166,200,0.8)";
    ctx.font = "11px sans-serif";
    ctx.fillText(`θ=${t > 0 ? "+" : ""}${t}`, 6, y + 4);
  });

  ctx.beginPath();
  data.forEach((d, i) => {
    const x = mapX(i);
    const y = mapY(d.theta + d.se);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  for (let i = data.length - 1; i >= 0; i--) {
    const d = data[i];
    const x = mapX(i);
    const y = mapY(d.theta - d.se);
    ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(122,162,255,0.18)";
  ctx.fill();

  ctx.beginPath();
  data.forEach((d, i) => {
    const x = mapX(i);
    const y = mapY(d.theta);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#5ce1e6";
  ctx.lineWidth = 2.5;
  ctx.stroke();
}

function renderResults(auditStats) {
  els.finalVocab.textContent = state.finalVocab.toLocaleString();
  els.vocabCiText.textContent = `95%信頼区間: ${state.ciLow.toLocaleString()} 〜 ${state.ciHigh.toLocaleString()} words`;

  const lemmaVocab = Math.round((state.finalVocab * 1.55) / 100) * 100;
  els.vocabLemmaText.textContent = `辞書見出し語（Lemma）換算: 約 ${lemmaVocab.toLocaleString()} words`;

  const catScores = computeCategoryScores();
  renderArchetype(catScores);
  renderQualityAudit(auditStats);
  drawRadarChart(catScores);
  drawConvergenceCurve();
  renderLevelHeatmap();
  renderAuthors(catScores);

  els.boostSlider.value = 0;
  renderReadingSimulation(0);
  renderWeakWords();
}

function buildShareText() {
  return [
    `【LEXICAL X-RAY フランス語語彙サイズ診断】`,
    `推定語彙: ${state.finalVocab.toLocaleString()} words（95%CI: ${state.ciLow.toLocaleString()}〜${state.ciHigh.toLocaleString()}）`,
    `判定: ${els.cefrBadge.textContent} / ${els.archetypeTitle.textContent}`,
    `監査: ${els.qualityBadge.textContent} · ${els.metricTrap.textContent}`,
    `#LEXICALXRAY #フランス語学習 #語彙力診断`
  ].join("\n");
}

function downloadCsv() {
  const headers = ["qNum", "word", "isPseudo", "category", "level", "b", "known", "rt_ms", "thetaAfter", "seAfter"];
  const rows = state.history.map((h) => [
    h.qNum,
    `"${h.word}"`,
    h.isPseudo ? 1 : 0,
    h.category,
    h.level,
    h.b,
    h.known ? 1 : 0,
    h.rt,
    h.thetaAfter.toFixed(3),
    h.seAfter.toFixed(3)
  ]);
  const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `lexical_xray_fr_words_${state.finalVocab}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function saveShareCardImage() {
  const canvas = els.shareCanvas;
  const ctx = canvas.getContext("2d");

  const grad = ctx.createLinearGradient(0, 0, 1200, 630);
  grad.addColorStop(0, "#070913");
  grad.addColorStop(0.55, "#111936");
  grad.addColorStop(1, "#090d1c");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1200, 630);

  ctx.strokeStyle = "rgba(92,225,230,0.35)";
  ctx.lineWidth = 2;
  ctx.strokeRect(36, 36, 1128, 558);

  ctx.fillStyle = "#5ce1e6";
  ctx.font = "700 22px sans-serif";
  ctx.fillText("LEXICAL X-RAY · FRENCH IRT DIAGNOSTIC REPORT", 76, 102);

  ctx.fillStyle = "#eef2ff";
  ctx.font = "800 92px sans-serif";
  ctx.fillText(`${state.finalVocab.toLocaleString()} words`, 76, 225);

  ctx.fillStyle = "#9ba6c8";
  ctx.font = "500 28px sans-serif";
  ctx.fillText(`95% CI: ${state.ciLow.toLocaleString()} - ${state.ciHigh.toLocaleString()}   |   ${els.cefrBadge.textContent}`, 76, 282);

  ctx.fillStyle = "#eef2ff";
  ctx.font = "700 36px sans-serif";
  ctx.fillText(els.archetypeTitle.textContent, 76, 372);

  ctx.fillStyle = "#7aa2ff";
  ctx.font = "600 26px sans-serif";
  ctx.fillText(`${els.qualityBadge.textContent}  ·  ${els.metricTrap.textContent}  ·  ${els.metricVerify.textContent}`, 76, 435);

  ctx.fillStyle = "#9ba6c8";
  ctx.font = "500 22px sans-serif";
  ctx.fillText("2PL Bayesian IRT + Signal Detection Theory (d') + RT Audit", 76, 540);

  const link = document.createElement("a");
  link.download = `lexical_xray_fr_certificate_${state.finalVocab}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// イベント登録
els.btnStart.addEventListener("click", startTest);
els.btnYes.addEventListener("click", () => recordAnswer(true));
els.btnNo.addEventListener("click", () => recordAnswer(false));
els.btnUndo.addEventListener("click", undoLastAnswer);
els.btnRetry.addEventListener("click", startTest);
els.btnDownloadCsv.addEventListener("click", downloadCsv);
els.btnSaveImage.addEventListener("click", saveShareCardImage);

els.btnCopyShare.addEventListener("click", async () => {
  const text = buildShareText();
  try {
    await navigator.clipboard.writeText(text);
    els.btnCopyShare.textContent = "コピー完了！";
    setTimeout(() => (els.btnCopyShare.textContent = "結果をコピー"), 1800);
  } catch {
    alert(text);
  }
});

els.boostSlider.addEventListener("input", (e) => {
  renderReadingSimulation(Number(e.target.value));
});

document.addEventListener("keydown", (e) => {
  if (!views.test.classList.contains("active")) return;
  if (!els.cardVerify.classList.contains("hidden")) return;
  if (e.key === "ArrowRight") recordAnswer(true);
  if (e.key === "ArrowLeft") recordAnswer(false);
});
