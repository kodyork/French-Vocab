import json
import os
import random
import re
from wordfreq import top_n_list, zipf_frequency

# ==========================================
# LEXICAL X-RAY フランス語版 大規模単語DB自動生成スクリプト
# ==========================================

TARGET_REAL_WORDS = 3000
TARGET_PSEUDO_WORDS = 400
OUTPUT_FILE = "vocab-data-fr.js"

# 任意: 「単語\t日本語訳」形式のローカル仏和辞書TSVがあれば自動読み込み
LOCAL_DICT_PATH = "fr_ja_dict.tsv"

# フランス語カテゴリ分類ルール
ACADEMIC_SUFFIXES = (
    "tion", "sion", "logie", "métrie", "nomie",
    "isme", "iste", "ité", "ique", "aire", "oire", "tude"
)
BUSINESS_KEYWORDS = (
    "entr", "finan", "fisc", "fond", "marg", "audit",
    "act", "risq", "march", "budg", "capit", "invest", "contr"
)
LITERARY_SUFFIXES = (
    "esque", "ment", "ance", "ence", "eur", "euse", "ible", "able", "âtre"
)
ARCHAIC_PREFIXES = (
    "jadis", "nagu", "moult", "choir", "quérir", "derech", "surse", "adven"
)

# 抜打ち4択検証・読書シミュレーション用の厳選フランス語彙（Lv.1〜12相当）
CURATED_MEANINGS = {
    "améliorer": ("改善する、向上させる", "Nous devons améliorer notre méthode de travail."),
    "précis": ("正確な、的確な", "Les données doivent être parfaitement précises."),
    "négocier": ("交渉する", "Elle va négocier les termes du contrat."),
    "réticent": ("気が進まない、渋る", "Il était réticent à admettre son erreur."),
    "hypothèse": ("仮説", "Nous avons testé l'hypothèse en laboratoire."),
    "exploiter": ("活用する、開発する", "Nous pouvons exploiter l'IA pour automatiser ces tâches."),
    "ambigu": ("曖昧な、多義的な", "La formulation de la loi est ambiguë."),
    "scruter": ("綿密に調べる、精査する", "Les auditeurs vont scruter chaque facture."),
    "plausible": ("もっともらしい、妥当な", "Son explication semble tout à fait plausible."),
    "omniprésent": ("至る所にある、遍在する", "Les smartphones sont devenus omniprésents."),
    "pragmatique": ("実用主義の、現実的な", "Nous avons besoin d'une solution pragmatique."),
    "éphémère": ("儚い、つかの間の", "La gloire à l'ère numérique est souvent éphémère."),
    "atténuer": ("軽減する、緩和する", "Des mesures ont été prises pour atténuer le risque."),
    "ostensiblement": ("あからさまに、表向きは", "Il affichait ostensiblement son désaccord."),
    "flagorneur": ("おべっか使い、追従者", "Le dirigeant s'est entouré de flagorneurs."),
    "juxtaposer": ("並置する、対比させる", "L'exposition juxtapose l'art moderne et classique."),
    "ésotérique": ("難解な、秘教的な", "Ils débattaient de théories philosophiques ésotériques."),
    "obfusquer": ("曖昧にする、煙に巻く", "Le jargon sert souvent à obfusquer la vérité."),
    "cacophonie": ("不協和音、耳障りな騒音", "Une cacophonie de klaxons remplissait la rue."),
    "perspicace": ("洞察力の鋭い、明敏な", "Son analyse perspicace a impressionné le conseil."),
    "hégémonie": ("覇権、主導権", "L'entreprise a maintenu son hégémonie sur le marché."),
    "sanguin": ("血色の良い、情熱的な、楽観的な", "Il a un tempérament particulièrement sanguin."),
    "pusillanime": ("臆病な、気の小さい", "Un refus pusillanime d'assumer ses responsabilités."),
    "récalcitrant": ("反抗的な、手に負えない", "Une faction récalcitrante a bloqué la réforme."),
    "fongible": ("代替可能な（資産・通貨等）", "L'or et le pétrole sont des biens fongibles."),
    "pulchritude": ("美しさ（文語・雅語）", "Les critiques ont loué la pulchritude du poème."),
    "apothéose": ("神格化、極致、最高潮", "Cette symphonie fut l'apothéose de sa carrière."),
    "épistémologie": ("認識論", "L'épistémologie étudie la nature de la connaissance."),
    "lugubre": ("陰気な、不気味な、悲しげな", "Il arborait une expression lugubre toute la soirée."),
    "crépusculaire": ("薄明の、黄昏の", "Les chouettes sont des chasseurs crépusculaires.")
}

FR_WORD_PATTERN = re.compile(r"^[a-zàâäçéèêëîïôöùûüÿœæ]{4,18}$")


def load_local_dict() -> dict:
    """ローカルTSV(単語\\t意味)があれば読み込む"""
    dictionary = {}
    if not os.path.exists(LOCAL_DICT_PATH):
        print(f"[Info] {LOCAL_DICT_PATH} not found. Using CURATED_MEANINGS only.")
        return dictionary

    with open(LOCAL_DICT_PATH, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "\t" not in line:
                continue
            head, body = line.split("\t", 1)
            word = head.strip().lower()
            if FR_WORD_PATTERN.match(word) and word not in dictionary:
                cleaned = body.strip()[:36]
                if cleaned:
                    dictionary[word] = cleaned
    print(f"Loaded {len(dictionary)} definitions from {LOCAL_DICT_PATH}.")
    return dictionary


def classify_category(word: str, idx: int) -> str:
    w = word.lower()
    if any(k in w for k in BUSINESS_KEYWORDS):
        return "business"
    if any(w.startswith(p) for p in ARCHAIC_PREFIXES):
        return "archaic"
    if w.endswith(ACADEMIC_SUFFIXES) and len(w) >= 7:
        return "academic"
    if len(w) <= 6 and idx % 3 == 0:
        return "slang"
    if w.endswith(LITERARY_SUFFIXES):
        return "literary"
    categories = ["academic", "business", "literary", "slang", "archaic"]
    return categories[idx % 5]


def generate_french_pseudo_words(real_word_set: set, count: int) -> list:
    """フランス語の音韻・綴り規則に沿った架空の擬似単語を生成"""
    onsets = [
        "bl", "br", "ch", "cl", "cr", "dr", "fl", "fr",
        "gl", "gr", "pl", "pr", "qu", "tr", "v", "m", "p", "s"
    ]
    nuclei = ["a", "e", "i", "o", "u", "ou", "au", "ai", "oi", "é", "è"]
    codas = ["l", "r", "n", "m", "t", "s", "p", "nt", "rt", "nd", "ct"]
    suffixes = ["tion", "ment", "able", "ique", "oire", "euse", "er", "ir", "age", "ude", "ard", "et"]

    pseudo = set()
    random.seed(42)
    while len(pseudo) < count:
        w = (
            random.choice(onsets)
            + random.choice(nuclei)
            + random.choice(codas)
            + random.choice(suffixes)
        )
        if 6 <= len(w) <= 12 and w not in real_word_set and zipf_frequency(w, "fr") == 0.0:
            pseudo.add(w)
    return sorted(list(pseudo))


def build():
    local_dict = load_local_dict()
    print("Fetching French corpus frequency list (top 50,000)...")
    raw_words = top_n_list("fr", 50000)

    filtered = []
    seen_stems = set()
    for rank, w in enumerate(raw_words, start=1):
        if rank < 250:
            continue
        if not FR_WORD_PATTERN.match(w):
            continue
        if local_dict and w not in local_dict and w not in CURATED_MEANINGS:
            continue
        stem = w[:6] if len(w) > 7 else w
        if stem in seen_stems:
            continue
        seen_stems.add(stem)
        filtered.append((rank, w))

    print(f"Filtered candidate pool: {len(filtered)} words.")

    step = max(1, len(filtered) // TARGET_REAL_WORDS)
    sampled = [filtered[i] for i in range(0, len(filtered), step)][:TARGET_REAL_WORDS]

    vocab_entries = []
    for idx, (rank, word) in enumerate(sampled):
        norm_pos = idx / max(1, len(sampled) - 1)
        level = min(12, max(1, int(norm_pos * 12) + 1))
        b_val = round(-3.2 + norm_pos * 6.6, 3)
        a_val = round(1.35 + (idx % 5) * 0.08, 2)
        cat = classify_category(word, idx)

        if word in CURATED_MEANINGS:
            meaning, example = CURATED_MEANINGS[word]
        elif word in local_dict:
            meaning, example = local_dict[word], ""
        else:
            meaning, example = "", ""

        entry = {
            "word": word,
            "level": level,
            "b": b_val,
            "a": a_val,
            "category": cat,
            "meaning": meaning
        }
        if example:
            entry["example"] = example
        vocab_entries.append(entry)

    existing_words = {e["word"] for e in vocab_entries}
    for cw, (meaning, example) in CURATED_MEANINGS.items():
        if cw not in existing_words:
            z = zipf_frequency(cw, "fr")
            b_val = round(max(-3.0, min(3.4, (5.5 - z) * 1.4)), 3)
            level = min(12, max(1, int(((b_val + 3.2) / 6.6) * 12) + 1))
            vocab_entries.append({
                "word": cw,
                "level": level,
                "b": b_val,
                "a": 1.55,
                "category": classify_category(cw, len(vocab_entries)),
                "meaning": meaning,
                "example": example
            })

    real_word_set = set(raw_words)
    pseudo_words = generate_french_pseudo_words(real_word_set, TARGET_PSEUDO_WORDS)

    static_tail = """
const AUTHORS_DB = [
  {
    name: "サン＝テグジュペリ",
    work: "『星の王子さま (Le Petit Prince)』",
    targetVocab: 7000,
    favCategory: "literary",
    note: "平易で美しいフランス語。基礎〜中級語彙の定着と比喩の理解が鍵。"
  },
  {
    name: "アルベール・カミュ",
    work: "『異邦人 (L'Étranger)』",
    targetVocab: 10500,
    favCategory: "literary",
    note: "複合過去を基調とした乾いた文体。日常語と実存的なニュアンスの対比が特徴。"
  },
  {
    name: "Le Monde 編集部",
    work: "日刊紙ル・モンド 国際・経済記事",
    targetVocab: 14500,
    favCategory: "business",
    note: "洗練された時事表現、政治・経済の抽象語彙、皮肉を瞬時に読み解く力が必要。"
  },
  {
    name: "マルセル・プルースト",
    work: "『失われた時を求めて』",
    targetVocab: 20000,
    favCategory: "literary",
    note: "長大な複文構造と極めて繊細な感覚・心理描写を伴う最高峰の文学語彙。"
  },
  {
    name: "モリエール",
    work: "『人間嫌い (Le Misanthrope)』",
    targetVocab: 24000,
    favCategory: "archaic",
    note: "17世紀の古典フランス語・古語・韻文表現の宝庫。現代ネイティブでも注釈必須。"
  }
];

const READING_PASSAGES = [
  {
    minVocab: 0,
    maxVocab: 7500,
    segments: [
      { text: "Dans cette petite ville côtière, les touristes étaient d'abord " },
      { text: "réticents", isFog: true, meaning: "気が進まない", boostNeeded: 500 },
      { text: " à visiter le vieux phare après le coucher du soleil. Pourtant, ceux qui ont ignoré les avertissements " },
      { text: "ambigus", isFog: true, meaning: "曖昧な・多義的な", boostNeeded: 1500 },
      { text: " ont découvert une explication " },
      { text: "plausible", isFog: true, meaning: "もっともらしい・妥当な", boostNeeded: 2500 },
      { text: " aux lumières mystérieuses qui brillaient sur la baie." }
    ]
  },
  {
    minVocab: 7501,
    maxVocab: 14500,
    segments: [
      { text: "Alors que la connectivité numérique est devenue " },
      { text: "omniprésente", isFog: true, meaning: "至る所にある・遍在する", boostNeeded: 500 },
      { text: ", la véritable solitude se fait de plus en plus " },
      { text: "éphémère", isFog: true, meaning: "儚い・つかの間の", boostNeeded: 1500 },
      { text: ". Plutôt que de tenter d'" },
      { text: "obfusquer", isFog: true, meaning: "曖昧にする・煙に巻く", boostNeeded: 3000 },
      { text: " cette réalité par des artifices, il faut affronter le silence directement." }
    ]
  },
  {
    minVocab: 14501,
    maxVocab: 99999,
    segments: [
      { text: "Après l'orage d'été, une atmosphère " },
      { text: "crépusculaire", isFog: true, meaning: "薄明の・黄昏の", boostNeeded: 500 },
      { text: " envahissait la bibliothèque, troublée par la " },
      { text: "cacophonie", isFog: true, meaning: "不協和音・騒音", boostNeeded: 2000 },
      { text: " lointaine de la ville. Même le critique le plus " },
      { text: "perspicace", isFog: true, meaning: "洞察力の鋭い", boostNeeded: 3500 },
      { text: " ne pouvait trouver de défaut à la beauté silencieuse du manuscrit." }
    ]
  }
];
"""

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("// Auto-generated by build_vocab_db_fr.py\n")
        f.write(f"const VOCAB_DB = {json.dumps(vocab_entries, ensure_ascii=False)};\n\n")
        f.write(f"const PSEUDO_WORDS = {json.dumps(pseudo_words, ensure_ascii=False)};\n")
        f.write(static_tail)

    print(f"Done! Generated {OUTPUT_FILE} with {len(vocab_entries)} words and {len(pseudo_words)} pseudo words.")


if __name__ == "__main__":
    build()
