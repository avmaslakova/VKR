import os
import logging
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from typing import List, Dict


logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

EXPLAINER_PATH = os.path.join(
    BASE_DIR,
    "model",
    "shap_explainer.pkl"
)

FEATURE_LABELS = {

    # =====================================
    # EMOTIONS
    # =====================================

    "emo_confidence": "Уверенность определения эмоции",

    "emo_class": "Доминирующая эмоция",

    "emo_joy": "Уровень радости",

    "emo_sadness": "Уровень печали",

    "emo_anger": "Уровень агрессии",

    "emo_fear": "Уровень тревожности",

    "emo_surprise": "Эффект неожиданности",

    "emo_no_emotion": "Эмоциональная нейтральность",

    "emo_entropy": "Эмоциональное разнообразие",


    # =====================================
    # SENTIMENT
    # =====================================

    "sent_confidence": "Уверенность тональности",

    "sent_class": "Тип тональности",

    "sent_negative": "Негативная тональность",

    "sent_neutral": "Нейтральная тональность",

    "sent_positive": "Позитивная тональность",


    # =====================================
    # VAD
    # =====================================

    "valence": "Эмоциональная позитивность",

    "arousal": "Эмоциональная интенсивность",

    "dominance": "Эмоциональная доминантность",


    # =====================================
    # TOXICITY
    # =====================================

    "tox_class": "Тип токсичности",

    "tox_non_toxic": "Безопасность текста",

    "tox_obscenity": "Наличие грубой лексики",

    "tox_threat": "Уровень агрессивности",

    "tox_dangerous": "Потенциально опасный контент",


    # =====================================
    # TIME
    # =====================================

    "hour": "Время публикации",

    "dayofweek": "День недели",

    "is_weekend": "Публикация в выходной",

    "is_morning": "Утреннее время",

    "is_day": "Дневное время",

    "is_evening": "Вечернее время",

    "is_night": "Ночное время",


    # =====================================
    # ATTACHMENTS
    # =====================================

    "has_attachments": "Наличие вложений",

    "album": "Наличие альбома",

    "audio": "Наличие аудио",

    "doc": "Наличие документа",

    "link": "Наличие ссылки",

    "photo": "Наличие фотографии",

    "podcast": "Наличие подкаста",

    "poll": "Наличие опроса",

    "video": "Наличие видео",


    # =====================================
    # TEXT STRUCTURE
    # =====================================

    "char_len": "Длина текста",

    "avg_word_len": "Средняя длина слов",

    "lexical_diversity": "Разнообразие лексики",

    "hashtag_count": "Количество хэштегов",

    "has_hashtag": "Наличие хэштегов",

    "url_count": "Количество ссылок",

    "has_url": "Наличие ссылок",

    "caps_ratio": "Количество слов в верхнем регистре",

    "is_shouting": "Эффект крика",

    "emoji_count": "Количество emoji",

    "has_emoji": "Наличие emoji",

    "exclamation_count": "Количество восклицаний",

    "question_count": "Количество вопросов"
}

EXCLUDED_FEATURES = {

    # метаданные сообщества

    "members_count_log",

    "activity_freq",

    "activity"
}


class ExplainabilityEngine:

    def __init__(self):

        logger.info("📊 Инициализация ExplainabilityEngine")

        if not os.path.exists(EXPLAINER_PATH):
            raise FileNotFoundError(
                f"SHAP explainer не найден: {EXPLAINER_PATH}"
            )

        try:
            self.explainer = joblib.load(EXPLAINER_PATH)

            logger.info("✅ SHAP explainer успешно загружен")

        except Exception as e:
            logger.exception("❌ Ошибка загрузки explainer")
            raise e

    # =========================================
    # SHAP CALCULATION
    # =========================================
    def calculate_shap(
        self,
        features_df: pd.DataFrame,
        predicted_class: int
    ) -> pd.Series:

        """
        Вычисление SHAP-значений
        для предсказанного класса.
        """

        logger.info("🔍 Расчёт SHAP-значений")

        try:

            # Для XGBoost multiclass
            shap_values = self.explainer.shap_values(
                xgb.DMatrix(features_df)
            )

            # =====================================
            # MULTICLASS HANDLING
            # =====================================

            # Старый формат:
            # list[class][sample][feature]

            if isinstance(shap_values, list):

                logger.debug(
                    "SHAP format: list"
                )

                shap_vals_class = (
                    shap_values[predicted_class][0]
                )

            # Новый формат:
            # [samples, features, classes]

            elif (
                isinstance(shap_values, np.ndarray)
                and shap_values.ndim == 3
            ):

                logger.debug(
                    "SHAP format: ndarray"
                )

                shap_vals_class = (
                    shap_values[0, :, predicted_class]
                )

            else:

                raise ValueError(
                    f"Неподдерживаемый формат SHAP: "
                    f"{type(shap_values)}"
                )

            shap_series = pd.Series(
                shap_vals_class,
                index=features_df.columns
            )

            logger.info(
                "✅ SHAP успешно рассчитан"
            )

            return shap_series

        except Exception as e:

            logger.exception(
                "❌ Ошибка расчёта SHAP"
            )

            # fallback
            return pd.Series(
                np.zeros(len(features_df.columns)),
                index=features_df.columns
            )

    # =========================================
    # TOP FEATURES
    # =========================================
    def get_top_features(
        self,
        shap_values: pd.Series,
        top_n: int = 10
    ) -> pd.Series:

        """
        Возвращает наиболее важные признаки.
        """

        logger.info(
            "📈 Формирование top-features"
        )

        filtered_values = shap_values.drop(
            labels=EXCLUDED_FEATURES,
            errors="ignore"
        )

        return (
            filtered_values
            .abs()
            .sort_values(ascending=False)
            .head(top_n)
        )

    # =========================================
    # EXPLANATIONS
    # =========================================
    def generate_explanations(
        self,
        features: pd.Series,
        shap_values: pd.Series,
        top_features: pd.Series
    ) -> List[Dict]:

        """
        Генерация текстовых интерпретаций.
        """

        logger.info(
            "🧠 Генерация объяснений"
        )

        explanations = []

        for feature_name in top_features.index:

            shap_value = shap_values[feature_name]

            feature_value = features[feature_name]

            display_name = FEATURE_LABELS.get(
                feature_name,
                feature_name
            )

            positive = shap_value > 0

            if positive:

                impact_text = (
                    "Этот фактор помогает "
                    "повысить ожидаемую "
                    "вовлечённость аудитории."
                )

                impact_short = (
                    "Положительное влияние"
                )

                emoji = "📈"

            else:

                impact_text = (
                    "Этот фактор может "
                    "снижать вовлечённость "
                    "аудитории."
                )

                impact_short = (
                    "Негативное влияние"
                )

                emoji = "📉"

            explanations.append({

                "feature": display_name,

                "raw_feature": feature_name,

                "value": float(feature_value),

                "shap_value": float(shap_value),

                "direction": (
                    "positive"
                    if positive
                    else "negative"
                ),

                "impact": impact_text,

                "impact_short": impact_short,

                "emoji": emoji
            })

        logger.info(
            f"✅ Сгенерировано "
            f"{len(explanations)} объяснений"
        )

        return explanations