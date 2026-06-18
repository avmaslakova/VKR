import logging
import pandas as pd

from typing import List, Dict


logger = logging.getLogger(__name__)

FEATURE_RECOMMENDATIONS = {

    # =====================================
    # EMOTIONS
    # =====================================

    "emo_joy": {
        "title": "Добавить больше позитивных эмоций",
        "description": (
            "Позитивно окрашенные публикации "
            "чаще вызывают реакции аудитории."
        ),
        "emoji": "😊"
    },

    "emo_sadness": {
        "title": "Снизить эмоциональную тяжесть текста",
        "description": (
            "Избыточно негативный эмоциональный фон "
            "может снижать вовлечённость."
        ),
        "emoji": "😔"
    },

    "emo_anger": {
        "title": "Сделать формулировки менее агрессивными",
        "description": (
            "Высокий уровень агрессии может "
            "негативно восприниматься аудиторией."
        ),
        "emoji": "⚠️"
    },

    "emo_fear": {
        "title": "Уменьшить тревожность контента",
        "description": (
            "Избыточное давление на эмоции страха "
            "может ухудшать восприятие публикации."
        ),
        "emoji": "😟"
    },

    "emo_surprise": {
        "title": "Добавить элементы неожиданности",
        "description": (
            "Неожиданные или необычные элементы "
            "могут повысить интерес аудитории."
        ),
        "emoji": "🎯"
    },

    "emo_no_emotion": {
        "title": "Сделать текст эмоциональнее",
        "description": (
            "Слишком нейтральный текст может "
            "хуже удерживать внимание."
        ),
        "emoji": "✨"
    },

    # =====================================
    # SENTIMENT
    # =====================================

    "sent_positive": {
        "title": "Усилить позитивную тональность",
        "description": (
            "Позитивная подача часто способствует "
            "росту вовлечённости."
        ),
        "emoji": "🌟"
    },

    "sent_negative": {
        "title": "Снизить негативную тональность",
        "description": (
            "Избыточная негативность может "
            "ухудшать реакцию аудитории."
        ),
        "emoji": "📉"
    },

    # =====================================
    # TOXICITY
    # =====================================

    "tox_obscenity": {
        "title": "Уменьшить количество грубой лексики",
        "description": (
            "Нецензурные выражения могут "
            "снижать качество восприятия контента."
        ),
        "emoji": "🛑"
    },

    "tox_threat": {
        "title": "Снизить агрессивность текста",
        "description": (
            "Агрессивные формулировки могут "
            "отталкивать аудиторию."
        ),
        "emoji": "⚠️"
    },

    "tox_dangerous": {
        "title": "Сделать контент безопаснее",
        "description": (
            "Потенциально опасный контент "
            "может негативно влиять "
            "на реакцию пользователей."
        ),
        "emoji": "🛡️"
    },

    # =====================================
    # STRUCTURE
    # =====================================

    "emoji_count": {
        "title": "Добавить визуальные эмоциональные элементы",
        "description": (
            "Emoji помогают сделать публикацию "
            "более выразительной."
        ),
        "emoji": "😀"
    },

    "question_count": {
        "title": "Добавить вовлекающие вопросы",
        "description": (
            "Вопросительные конструкции могут "
            "стимулировать обсуждение."
        ),
        "emoji": "❓"
    },

    "exclamation_count": {
        "title": "Сделать текст динамичнее",
        "description": (
            "Эмоционально акцентированные фразы "
            "лучше привлекают внимание."
        ),
        "emoji": "❗"
    },

    "lexical_diversity": {
        "title": "Сделать текст разнообразнее",
        "description": (
            "Более разнообразная лексика "
            "делает публикацию интереснее."
        ),
        "emoji": "📝"
    },

    "char_len": {
        "title": "Оптимизировать длину публикации",
        "description": (
            "Слишком короткие или слишком длинные "
            "публикации могут хуже восприниматься."
        ),
        "emoji": "📏"
    },

    "has_attachments": {
        "title": "Добавить медиаконтент",
        "description": (
            "Публикации с изображениями или видео "
            "обычно получают больше внимания."
        ),
        "emoji": "📷"
    }
}

EXCLUDED_FEATURES = {

    # метаданные сообщества

    "members_count_log",

    "activity_freq",

    "activity"
}

class RecommendationEngine:

    def __init__(self):

        logger.info(
            "💡 RecommendationEngine initialized"
        )

    # =========================================
    # MAIN METHOD
    # =========================================
    def generate_recommendations(
        self,
        features: pd.Series,
        shap_values: pd.Series
    ) -> List[Dict]:

        """
        Генерация рекомендаций
        на основе признаков и SHAP.
        """

        logger.info(
            "🧠 Генерация рекомендаций"
        )

        recommendations = []

        recommendations.extend(
            self._emotion_rules(features)
        )

        recommendations.extend(
            self._toxicity_rules(features)
        )

        recommendations.extend(
            self._metadata_rules(features)
        )

        recommendations.extend(
            self._engagement_rules(
                features,
                shap_values
            )
        )

        logger.info(
            f"✅ Сгенерировано "
            f"{len(recommendations)} рекомендаций"
        )

        return recommendations

    # =========================================
    # EMOTIONS
    # =========================================
    def _emotion_rules(
        self,
        features: pd.Series
    ) -> List[Dict]:

        recs = []

        arousal = features.get("arousal", 0)

        if arousal < 0.35:

            recs.append({
                "type": "emotion",
                "priority": "medium",
                "title": "Повысить эмоциональную выразительность",
                "description": (
                    "Текст имеет низкий уровень "
                    "эмоциональной активации."
                ),
                "emoji": "🔥"
            })

        positive = features.get(
            "sent_positive",
            0
        )

        if positive < 0.2:

            recs.append({
                "type": "sentiment",
                "priority": "low",
                "title": "Добавить позитивные элементы",
                "description": (
                    "Позитивная тональность "
                    "выражена слабо."
                ),
                "emoji": "😊"
            })

        joy = features.get("emo_joy", 0)

        if joy < 0.15:

            recs.append({
                "type": "emotion",
                "priority": "low",
                "title": "Усилить эмоциональную окраску",
                "description": (
                    "Рекомендуется добавить "
                    "эмоционально окрашенные "
                    "формулировки."
                ),
                "emoji": "✨"
            })

        return recs

    # =========================================
    # TOXICITY
    # =========================================
    def _toxicity_rules(
        self,
        features: pd.Series
    ) -> List[Dict]:

        recs = []

        obscenity = features.get(
            "tox_obscenity",
            0
        )

        threat = features.get(
            "tox_threat",
            0
        )

        dangerous = features.get(
            "tox_dangerous",
            0
        )

        max_tox = max(
            obscenity,
            threat,
            dangerous
        )

        if max_tox > 0.5:

            recs.append({
                "type": "toxicity",
                "priority": "high",
                "title": "Снизить уровень агрессивности",
                "description": (
                    "Обнаружены признаки "
                    "токсичного контента."
                ),
                "emoji": "⚠️"
            })

        elif max_tox > 0.3:

            recs.append({
                "type": "toxicity",
                "priority": "medium",
                "title": "Сделать формулировки мягче",
                "description": (
                    "Умеренный уровень "
                    "токсичности может "
                    "негативно влиять "
                    "на устойчивую вовлечённость."
                ),
                "emoji": "🛡️"
            })

        return recs

    # =========================================
    # METADATA
    # =========================================
    def _metadata_rules(
        self,
        features: pd.Series
    ) -> List[Dict]:

        recs = []

        hour = features.get("hour", 12)

        if hour < 6 or hour > 23:

            recs.append({
                "type": "metadata",
                "priority": "medium",
                "title": "Изменить время публикации",
                "description": (
                    "Выбранное время публикации "
                    "может снижать охват аудитории."
                ),
                "emoji": "🕒"
            })

        attachments = features.get(
            "has_attachments",
            0
        )

        if attachments == 0:

            recs.append({
                "type": "metadata",
                "priority": "low",
                "title": "Добавить медиаконтент",
                "description": (
                    "Публикации с вложениями "
                    "часто получают "
                    "более высокую вовлечённость."
                ),
                "emoji": "📷"
            })

        return recs

    # =========================================
    # SHAP-BASED RULES
    # =========================================
    def _engagement_rules(
            self,
            features: pd.Series,
            shap_values: pd.Series
    ) -> List[Dict]:

        recs = []

        negative_features = (

            shap_values
            .sort_values()
            .head(5)
        )

        for feature_name, shap_value in (
                negative_features.items()
        ):

            # игнорируем слабое влияние

            if shap_value > -0.03:
                continue

            # исключаем ненужные признаки

            if feature_name in EXCLUDED_FEATURES:
                continue

            recommendation = (
                FEATURE_RECOMMENDATIONS.get(
                    feature_name
                )
            )

            if recommendation is None:
                continue

            recs.append({

                "type": "shap",

                "priority": "high",

                "feature": feature_name,

                "title": recommendation["title"],

                "description": (
                    recommendation["description"]
                ),

                "emoji": recommendation["emoji"],

                "shap_value": float(shap_value)
            })

        return recs