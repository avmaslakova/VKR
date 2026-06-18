# === Стандартная библиотека ===
import os
import re
import string
import logging
import warnings
from typing import Dict, List, Optional, Set

# === Работа с данными ===
import numpy as np
import pandas as pd
import emoji
import joblib

# === NLP и морфология ===
import pymorphy3
import nltk
from nltk.corpus import stopwords
import fasttext
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import entropy
from sklearn.metrics.pairwise import cosine_similarity

# === Deep Learning ===
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === Настройка логирования ===
logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(name)s | %(message)s')

# === Настройка ===
warnings.filterwarnings('ignore')
nltk.download('stopwords', quiet=True)

# === Глобальные константы ===
SEED = 42
np.random.seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FEATURE_COLUMNS = [
    'emo_confidence', 'emo_class', 'emo_joy', 'emo_sadness', 'emo_anger',
    'emo_fear', 'emo_surprise', 'emo_no_emotion', 'emo_entropy',
    'sent_confidence', 'sent_class', 'sent_negative', 'sent_neutral',
    'sent_positive', 'valence', 'arousal', 'dominance', 'tox_class',
    'tox_non_toxic', 'tox_obscenity', 'tox_threat', 'tox_dangerous', 'hour',
    'dayofweek', 'is_weekend', 'is_morning', 'is_day', 'is_evening',
    'is_night', 'has_attachments', 'album', 'audio', 'doc', 'link', 'photo',
    'podcast', 'poll', 'video', 'char_len', 'avg_word_len',
    'lexical_diversity', 'hashtag_count', 'has_hashtag', 'url_count',
    'has_url', 'caps_ratio', 'is_shouting', 'emoji_count', 'has_emoji',
    'exclamation_count', 'question_count', 'members_count_log',
    'activity_freq'
]

# === Глобальная инициализация моделей (загружаются ОДИН раз) ===
logger.info("Загрузка NLP-моделей...")

# 1. Sentiment
SENT_MODEL_NAME = "cointegrated/rubert-tiny-sentiment-balanced"
sent_tokenizer = AutoTokenizer.from_pretrained(SENT_MODEL_NAME)
sent_model = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL_NAME).to(DEVICE)
sent_model.eval()

# 2. Emotion
EMO_MODEL_NAME = "cointegrated/rubert-tiny2-cedr-emotion-detection"
emo_tokenizer = AutoTokenizer.from_pretrained(EMO_MODEL_NAME)
emo_model = AutoModelForSequenceClassification.from_pretrained(EMO_MODEL_NAME).to(DEVICE)
emo_model.eval()

# 3. Toxicity
TOX_MODEL_NAME = "cointegrated/rubert-tiny-toxicity"
tox_tokenizer = AutoTokenizer.from_pretrained(TOX_MODEL_NAME)
tox_model = AutoModelForSequenceClassification.from_pretrained(TOX_MODEL_NAME).to(DEVICE)
tox_model.eval()

# 4. Activity frequency map (из Главы 2)
ACTIVITY_FREQ_MAP = {
    'City community': 69114,
    'Internet media': 62183,
    'Classifieds': 19824,
    'Auto Goods': 15942,
    'Humor': 12763,
    'Blog': 12408,
    'Medicine': 9930,
    'Tourism, travel': 9269,
    'Food, recipes': 9014,
    'Other goods': 8757,
    'Job search': 8720,
    'Society': 8154,
    'Fashion, clothing, shoes': 7365,
    'Personal care': 6449,
    'Real Estate': 6414,
    'Cars': 6411,
    'Electronics': 4896,
    'Science': 4892,
    'Radio Station': 4785,
    'Technology, electronics': 4771,
    'Education': 4362,
    'Car owners': 3610,
    'Military arts': 3608,
    'Blogger': 3165,
    'Cooking': 2954,
    'Creative work': 2930,
    'Music sharing': 2912,
    'Government Organization': 2607,
    'Style, fashion': 2503,
    'Animation': 1969,
    'Basketball': 1703,
    'Charity': 1479,
    'Travel Agency': 1436,
    'Beauty Salon': 1370,
    'Other music': 1168,
    'Fan community': 1079,
    'Photography': 1076,
    'Sports Organization': 950,
    'Business': 929,
    'Show, program': 911,
    'Astrology, esotericism': 756,
    'College': 646,
    'Websites': 519,
    'Mobile technology': 490,
    'Book': 409,
    'Consulting, business services': 274,
    'Institute': 257,
    'Bank, Financial Institution': 194,
    'Flowers': 134,
    'VK': 111,
    'Other': 70
}

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
HTML_PATTERN = re.compile(r'<.*?>')
WHITESPACE_PATTERN = re.compile(r'\s+')
HASHTAG_PATTERN = re.compile(r'#\w+')

logger.info("Модели успешно загружены")

DEFAULT_VAD_LEXICON_PATH = "model/ru_vad_lexicon.csv"
DEFAULT_FASTTEXT_PATH = "model/ru_word2vec.bin"
DEFAULT_TFIDF_PATH = "model/tfidf_weights.pkl"

# Глобальные переменные для кэширования (загружаются один раз)
_LEX_MATRIX: Optional[np.ndarray] = None
_LEX_VAD_MATRIX: Optional[np.ndarray] = None
_VALID_WORDS: Optional[List[str]] = None
_LEMMA_VEC_CACHE: Optional[Dict[str, np.ndarray]] = None
_TFIDF_WEIGHTS: Optional[Dict[str, float]] = None
_CACHE_WORDS: Optional[List[str]] = None
_WORD_TO_IDX: Optional[Dict[str, int]] = None
_CACHE_MATRIX: Optional[np.ndarray] = None
_ALL_SIMS: Optional[np.ndarray] = None
_RESOURCES_LOADED: bool = False

_morph = pymorphy3.MorphAnalyzer()
_RE_TOKEN = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_STOP_WORDS = set(stopwords.words('russian'))
_ALLOWED_POS = {"NOUN", "ADJF", "ADJS", "VERB", "INFN", "ADVB"}

_VAD_STATE = {
    "loaded": False,
    "lex_matrix": None,
    "lex_vad_matrix": None,
    "valid_words": [],
    "word_to_idx": {},
    "cache_matrix": None,
    "all_sims": None,
    "tfidf_weights": {},
    "morph": None,
    "stop_words": _STOP_WORDS.copy()
}


# =============================================================================
# === ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (работают с одним текстом) ===
# =============================================================================

def clean_text_single(text: str) -> str:
    """Очистка одного текста: удаление URL, HTML, нормализация пробелов"""
    if not isinstance(text, str):
        return ""
    text = URL_PATTERN.sub('', text)
    text = HTML_PATTERN.sub('', text)
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = WHITESPACE_PATTERN.sub(' ', text)
    return text.strip()


def extract_basic_features_single(text: str, meta: Optional[Dict] = None) -> Dict[str, float]:
    """Извлечение базовых текстовых и структурных признаков"""
    text_clean = clean_text_single(text)

    # Базовые метрики
    char_len = len(text_clean)
    words = text_clean.split() if text_clean else []
    word_count = len(words)

    # Защита от деления на ноль
    avg_word_len = np.mean([len(w) for w in words]) if word_count > 0 else 0.0
    unique_words = len(set(words)) if word_count > 0 else 0
    lexical_diversity = unique_words / max(word_count, 1)

    # Caps ratio
    caps_ratio = sum(1 for c in text_clean if c.isupper()) / max(char_len, 1)

    # Пунктуация
    exclamation_count = text_clean.count('!')
    question_count = text_clean.count('?')

    # Эмодзи и хэштеги
    emoji_count = sum(1 for c in text_clean if c in emoji.EMOJI_DATA)
    hashtag_count = len(HASHTAG_PATTERN.findall(text_clean))

    # Метаданные
    has_attachments = int(meta.get('has_attachments', False)) if meta else 0

    # Activity frequency (из маппинга)
    activity_raw = meta.get('activity', 'Other') if meta else 'Other'
    activity_freq = ACTIVITY_FREQ_MAP.get(activity_raw, ACTIVITY_FREQ_MAP.get('Other', 50))

    return {
        'char_len': float(char_len),
        'avg_word_len': float(avg_word_len),
        'caps_ratio': float(caps_ratio),
        'lexical_diversity': float(lexical_diversity),
        'exclamation_count': float(exclamation_count),
        'question_count': float(question_count),
        'emoji_count': float(emoji_count),
        'hashtag_count': float(hashtag_count),
        'has_attachments': float(has_attachments),
        'activity_freq': float(activity_freq)
    }


def extract_date_features_single(meta: Optional[Dict] = None) -> Dict[str, float]:
    """Извлечение временных признаков из meta"""
    if not meta:
        return {'hour': 12.0}  # дефолт

    hour = meta.get('hour', 12)
    return {'hour': float(hour)}


def _run_model_inference(tokenizer, model, text: str, labels: List[str], max_length: int = 256) -> Dict[str, float]:
    """Универсальная функция для инференса RuBERT-моделей"""
    if not text or len(text.strip()) < 10:
        # Возвращаем равномерное распределение для коротких текстов
        n_classes = len(labels)
        probs = np.ones(n_classes) / n_classes
        result = {f"{labels[i]}": float(probs[i]) for i in range(n_classes)}
        result['confidence'] = float(1.0 / n_classes)
        result['class'] = float(0)
        return result

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=max_length
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**inputs).logits
        if model.config.problem_type == "multi_label_classification":
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        else:
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    result = {f"{labels[i]}": float(probs[i]) for i in range(len(labels))}
    result['confidence'] = float(probs.max())
    result['class'] = float(probs.argmax())
    return result


def get_sentiment_single(text: str) -> Dict[str, float]:
    """Анализ тональности: возвращает sent_* признаки"""
    labels = ["negative", "neutral", "positive"]
    result = _run_model_inference(sent_tokenizer, sent_model, text, labels, max_length=256)
    return {
        'sent_confidence': result['confidence'],
        'sent_negative': result['negative'],
        'sent_neutral': result['neutral'],
        'sent_positive': result['positive']
    }


def get_emotion_single(text: str) -> Dict[str, float]:
    """Детекция эмоций: возвращает emo_* признаки"""
    labels = ["joy", "sadness", "anger", "fear", "surprise", "no_emotion"]
    result = _run_model_inference(emo_tokenizer, emo_model, text, labels, max_length=256)
    return {
        'emo_confidence': result['confidence'],
        'emo_joy': result['joy'],
        'emo_sadness': result['sadness'],
        'emo_anger': result['anger'],
        'emo_fear': result['fear'],
        'emo_surprise': result['surprise'],
        'emo_no_emotion': result['no_emotion']
    }


def get_toxicity_single(text: str) -> Dict[str, float]:
    """Детекция токсичности: возвращает tox_* признаки"""
    labels = ["non_toxic", "insult", "obscenity", "threat", "dangerous"]
    result = _run_model_inference(tox_tokenizer, tox_model, text, labels, max_length=512)
    return {
        'tox_confidence': result['confidence'],
        'tox_obscenity': result['obscenity'],
        'tox_threat': result['threat'],
        'tox_dangerous': result['dangerous']
    }


def init_vad_pipeline(
    lexicon_path: str = DEFAULT_VAD_LEXICON_PATH,
    ft_model_path: str = DEFAULT_FASTTEXT_PATH,
    tfidf_path: str = DEFAULT_TFIDF_PATH,
    stop_words_path: Optional[str] = None
) -> bool:
    """
    Загружает все ресурсы для VAD-инференса.
    Вызывается ОДИН РАЗ при старте сервиса или в начале ноутбука.
    Возвращает True при успешной загрузке.
    """
    global _VAD_STATE
    try:
        # 1. Лексикон
        if not os.path.exists(lexicon_path):
            logger.warning("Лексикон не найден: %s", lexicon_path)
            return False

        lex = pd.read_csv(lexicon_path, sep=";", encoding="utf-8")
        lex.columns = lex.columns.str.strip().str.lower()

        for col in ["valence", "arousal", "dominance"]:
            lex[col] = pd.to_numeric(
                lex[col].astype(str).str.replace(",", "."), errors="coerce"
            )

        lex = lex.dropna(subset=["valence", "arousal", "dominance", "russian word"])
        if lex["russian word"].duplicated().any():
            lex = lex.groupby("russian word")[["valence", "arousal", "dominance"]].mean().reset_index()

        # Нормализация в [0, 1]
        v_max = lex[["valence", "arousal", "dominance"]].max().max()
        if v_max > 1.5:
            for col in ["valence", "arousal", "dominance"]:
                lex[col] = (lex[col] - 1.0) / 8.0
        lex[["valence", "arousal", "dominance"]] = lex[["valence", "arousal", "dominance"]].clip(0.0, 1.0)
        lex_dict = lex.set_index("russian word")[["valence", "arousal", "dominance"]].to_dict("index")

        # 2. FastText
        if not os.path.exists(ft_model_path):
            logger.warning("FastText модель не найдена: %s", ft_model_path)
            return False

        ft_model = fasttext.load_model(ft_model_path)
        lemma_vec_cache = {}
        for word in lex_dict.keys():
            vec = ft_model.get_word_vector(word)
            if np.linalg.norm(vec) > 1e-5:
                lemma_vec_cache[word] = vec.reshape(1, -1).astype(np.float32)
        del ft_model

        if not lemma_vec_cache:
            logger.warning("Нет пересечений между лексиконом и FastText")
            return False

        valid_words = list(lemma_vec_cache.keys())
        lex_matrix = np.vstack([lemma_vec_cache[w] for w in valid_words])
        lex_vad_matrix = np.array([
            [lex_dict[w]["valence"], lex_dict[w]["arousal"], lex_dict[w]["dominance"]]
            for w in valid_words
        ], dtype=np.float32)

        # 3. Матрицы сходства
        word_to_idx = {w: i for i, w in enumerate(valid_words)}
        all_sims = cosine_similarity(lex_matrix, lex_matrix)

        # 4. TF-IDF веса
        tfidf_weights = {}
        if os.path.exists(tfidf_path):
            tfidf_weights = joblib.load(tfidf_path)
        else:
            logger.info("TF-IDF веса не найдены: %s. Будут использоваться единичные веса.", tfidf_path)

        # 5. Морфология и стоп-слова
        morph = pymorphy3.MorphAnalyzer()
        if stop_words_path and os.path.exists(stop_words_path):
            with open(stop_words_path, "r", encoding="utf-8") as f:
                _VAD_STATE["stop_words"] = set(line.strip().lower() for line in f if line.strip())

        # Сохраняем в состояние
        _VAD_STATE.update({
            "loaded": True,
            "lex_matrix": lex_matrix,
            "lex_vad_matrix": lex_vad_matrix,
            "valid_words": valid_words,
            "word_to_idx": word_to_idx,
            "cache_matrix": lex_matrix.copy(),
            "all_sims": all_sims,
            "tfidf_weights": tfidf_weights,
            "morph": morph
        })

        logger.info("VAD-пайплайн инициализирован: %d слов в лексиконе", len(valid_words))
        return True

    except Exception as e:
        logger.error("Ошибка инициализации VAD-пайплайна: %s", e, exc_info=True)
        _VAD_STATE["loaded"] = False
        return False


# =============================================================================
# ПРЕПРОЦЕССИНГ И ВЫЧИСЛЕНИЕ VAD
# =============================================================================
def _preprocess_text_single(text: str) -> List[str]:
    """Лемматизация одного текста с фильтрацией по POS и стоп-словам."""
    if not isinstance(text, str) or not _VAD_STATE["loaded"]:
        return []

    morph = _VAD_STATE["morph"]
    stop_words = _VAD_STATE["stop_words"]
    lemmas = []
    for tok in _RE_TOKEN.findall(text.lower()):
        parsed = morph.parse(tok)[0]
        lemma, pos = parsed.normal_form, parsed.tag.POS
        if lemma in stop_words or pos not in _ALLOWED_POS:
            continue
        lemmas.append(lemma)
    return lemmas


def _compute_vad_single(lemmas: List[str], top_k: int = 3, sim_threshold: float = 0.05) -> Dict[str, float]:
    """Вычисление VAD для списка лемм через взвешенное усреднение соседей."""
    if not lemmas or not _VAD_STATE["loaded"]:
        return {"valence": 0.5, "arousal": 0.5, "dominance": 0.5}

    all_sims = _VAD_STATE["all_sims"]
    word_to_idx = _VAD_STATE["word_to_idx"]
    lex_vad_matrix = _VAD_STATE["lex_vad_matrix"]
    tfidf_weights = _VAD_STATE["tfidf_weights"]

    sum_vad = np.zeros(3, dtype=np.float32)
    total_w = 0.0

    for lemma in lemmas:
        if lemma not in word_to_idx:
            continue

        idx = word_to_idx[lemma]
        sims = all_sims[idx]
        mask = sims >= sim_threshold
        if not np.any(mask):
            continue

        idx_s = np.where(mask)[0]
        k = min(top_k, len(idx_s))
        top_idx = idx_s[np.argsort(sims[idx_s])[-k:]]

        v_sims = sims[top_idx]
        v_vads = lex_vad_matrix[top_idx]
        vad_avg = np.average(v_vads, axis=0, weights=v_sims)

        word_weight = tfidf_weights.get(lemma, 1.0) * v_sims.max()
        if word_weight > 0:
            sum_vad += vad_avg * word_weight
            total_w += word_weight

    avg = (sum_vad / total_w) if total_w > 0 else np.array([0.5, 0.5, 0.5], dtype=np.float32)
    return {"valence": float(avg[0]), "arousal": float(avg[1]), "dominance": float(avg[2])}


def get_vad_single(text: str, top_k: int = 3, sim_threshold: float = 0.05) -> Dict[str, float]:
    """Публичный интерфейс для получения VAD-профиля текста."""
    if not _VAD_STATE["loaded"]:
        logger.warning("VAD-ресурсы не загружены. Возвращаются нейтральные значения. Вызовите init_vad_pipeline().")
        return {"valence": 0.5, "arousal": 0.5, "dominance": 0.5}
    lemmas = _preprocess_text_single(text)
    return _compute_vad_single(lemmas, top_k, sim_threshold)


# =============================================================================
# УТИЛИТА ДЛЯ СОЗДАНИЯ TF-IDF ВЕСОВ (ЭТАП ОБУЧЕНИЯ / ГЛАВА 2)
# =============================================================================
def build_and_save_tfidf_weights(lemmas_list: List[List[str]], output_path: str) -> bool:
    """
    Формирует и сохраняет TF-IDF веса на основе обучающей выборки.
    Вызывается ОДИН РАЗ после лемматизации датасета в ноутбуке Главы 2.
    """
    try:
        lemma_docs = [" ".join(l) for l in lemmas_list if l]
        if not lemma_docs:
            logger.warning("Пустой список лемм для TF-IDF")
            return False

        tfidf_vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        tfidf_vec.fit(lemma_docs)
        weights = dict(zip(tfidf_vec.get_feature_names_out(), tfidf_vec.idf_))

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        joblib.dump(weights, output_path)
        logger.info("TF-IDF веса сохранены: %d слов -> %s", len(weights), output_path)
        return True
    except Exception as e:
        logger.error("Ошибка при сохранении TF-IDF весов: %s", e, exc_info=True)
        return False


def get_aggregated_single(emotion_feats: Dict, toxicity_feats: Dict) -> Dict[str, float]:
    """Агрегированные признаки: emo_entropy и др."""
    # Emo entropy
    emo_probs = np.array([
        emotion_feats.get('emo_joy', 0),
        emotion_feats.get('emo_sadness', 0),
        emotion_feats.get('emo_anger', 0),
        emotion_feats.get('emo_fear', 0),
        emotion_feats.get('emo_surprise', 0)
    ])
    emo_probs = emo_probs + 1e-9  # для стабильности энтропии
    emo_entropy = float(entropy(emo_probs))

    return {
        'emo_entropy': emo_entropy
    }


# =============================================================================
# === ГЛАВНАЯ ФУНКЦИЯ: сборка всех признаков в один DataFrame ===
# =============================================================================

def extract_features(
        text: str,
        meta: Optional[Dict] = None,
        feature_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Основная функция извлечения признаков для одного поста.
    Требует предварительного вызова init_vad_pipeline() и инициализации остальных моделей.

    Args:
        text: текст поста
        meta: метаданные {'hour': int, 'has_attachments': bool, 'activity': str, ...}
        feature_columns: список колонок в строгом порядке для модели.
                         Если None, используется глобальный FEATURE_COLUMNS.

    Returns:
        pd.DataFrame с одной строкой и колонками в порядке feature_columns
    """
    if not _VAD_STATE["loaded"]:
        logger.warning("VAD-пайплайн не инициализирован! Вызовите init_vad_pipeline() до extract_features().")

    # 1. Вызов внешних пайплайнов (замените на реальные импорты/функции вашего проекта)
    basic = extract_basic_features_single(text, meta)
    date_feats = extract_date_features_single(meta)
    sentiment = get_sentiment_single(text)
    emotion = get_emotion_single(text)
    toxicity = get_toxicity_single(text)
    vad = get_vad_single(text)
    aggregated = get_aggregated_single(emotion, toxicity)

    # 2. Сборка полного словаря
    all_feats = {}
    all_feats.update(basic)
    all_feats.update(date_feats)
    all_feats.update(sentiment)
    all_feats.update(emotion)
    all_feats.update(vad)
    all_feats.update(toxicity)
    all_feats.update(aggregated)

    # 3. Фильтрация и строгий порядок колонок
    cols = feature_columns or globals().get("FEATURE_COLUMNS", [])
    if not cols:
        raise ValueError("Не передан feature_columns и не найден глобальный FEATURE_COLUMNS")

    final_feats = {col: all_feats.get(col, 0.0) for col in cols}
    return pd.DataFrame([final_feats])[cols]