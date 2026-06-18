import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import (
    extract_features,
    init_vad_pipeline
)

from src.validation import (
    validate_text,
    validate_metadata,
    ValidationError
)

from src.prediction import EngagementPredictor
from src.explainability import ExplainabilityEngine
from src.recommendation_engine import RecommendationEngine


# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Прогноз вовлечённости VK",
    layout="wide"
)

st.title("📊 Интеллектуальный сервис прогнозирования вовлечённости")

st.markdown(
    "Введите текст публикации и метаданные. "
    "Сервис вернёт прогноз, интерпретацию и рекомендации."
)


# =========================
# LOAD MODELS (CACHE)
# =========================
@st.cache_resource
def load_components():

    predictor = EngagementPredictor()
    explainer = ExplainabilityEngine()
    recommender = RecommendationEngine()

    init_vad_pipeline()

    return predictor, explainer, recommender


predictor, explainer, recommender = load_components()


# =========================
# INPUT FORM
# =========================
with st.form("engagement_form"):

    col1, col2 = st.columns(2)

    with col1:
        text = st.text_area(
            "Текст публикации",
            height=150
        )

    with col2:
        st.subheader("📅 Метаданные")

        hour = st.slider("Час публикации", 0, 23, 12)

        photo = st.checkbox("📷 Фото")
        video = st.checkbox("🎥 Видео")
        audio = st.checkbox("🎵 Аудио")
        link = st.checkbox("🔗 Ссылка")
        doc = st.checkbox("📄 Документ")
        poll = st.checkbox("📊 Опрос")

        members_count = st.number_input(
            "Подписчики",
            min_value=1,
            max_value=100_000_000,
            value=1_000_000
        )

        activity = st.selectbox(
            "Тип сообщества",
            options=[
                'City community', 'Internet media', 'Classifieds', 'Auto Goods', 'Humor', 'Blog', 'Medicine', 'Tourism, travel', 'Food, recipes', 'Other goods', 'Job search', 'Society', 'Fashion, clothing, shoes', 'Personal care', 'Real Estate', 'Cars', 'Electronics', 'Science', 'Radio Station', 'Technology, electronics', 'Education', 'Car owners', 'Military arts', 'Blogger', 'Cooking', 'Creative work', 'Music sharing', 'Government Organization', 'Style, fashion', 'Animation', 'Basketball', 'Charity', 'Travel Agency', 'Beauty Salon', 'Other music', 'Fan community', 'Photography', 'Sports Organization', 'Business', 'Show, program', 'Astrology, esotericism', 'College', 'Websites', 'Mobile technology', 'Book', 'Consulting, business services', 'Institute', 'Bank, Financial Institution', 'Flowers', 'VK', 'Other'
            ]
        )

    submitted = st.form_submit_button("🔍 Анализировать")


# =========================
# MAIN PIPELINE
# =========================
if submitted:

    try:

        # =====================
        # VALIDATION
        # =====================
        validate_text(text)

        meta = {
            "hour": hour,
            "has_attachments": int(
                any([photo, video, audio, link, doc, poll])
            ),
            "photo": int(photo),
            "video": int(video),
            "audio": int(audio),
            "link": int(link),
            "doc": int(doc),
            "poll": int(poll),
            "members_count_log": np.log1p(members_count),
            "activity": activity
        }

        validate_metadata(meta)


        # =====================
        # FEATURES
        # =====================
        features_df = extract_features(
            text,
            meta=meta
        )


        # =====================
        # PREDICTION
        # =====================
        pred_class, pred_probs = predictor.predict(features_df)

        class_name = predictor.class_names[pred_class]
        confidence = pred_probs[pred_class] * 100


        # =====================
        # EXPLAINABILITY
        # =====================
        shap_values = explainer.calculate_shap(
            features_df,
            pred_class
        )

        top_features = explainer.get_top_features(shap_values)

        explanations = explainer.generate_explanations(
            features_df.iloc[0],
            shap_values,
            top_features
        )


        # =====================
        # RECOMMENDATIONS
        # =====================
        recommendations = recommender.generate_recommendations(
            features_df.iloc[0],
            shap_values
        )

        # =====================
        # TEXT ANALYSIS SUMMARY
        # =====================

        st.divider()

        st.subheader("📋 Анализ текста")

        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

        # =====================================
        # EMOTION
        # =====================================

        emotion_mapping = {

            "emo_joy": ("Радость", "😊"),

            "emo_sadness": ("Печаль", "😢"),

            "emo_anger": ("Агрессия", "😠"),

            "emo_fear": ("Тревожность", "😨"),

            "emo_surprise": ("Удивление", "😲"),

            "emo_no_emotion": ("Нейтральность", "😐")
        }

        emotion_scores = {

            key: features_df[key].iloc[0]

            for key in emotion_mapping.keys()
        }

        dominant_emotion = max(
            emotion_scores,
            key=emotion_scores.get
        )

        emotion_name, emotion_emoji = (
            emotion_mapping[dominant_emotion]
        )

        emotion_confidence = (
                emotion_scores[dominant_emotion]
                * 100
        )

        summary_col1.metric(

            "Доминирующая эмоция",

            f"{emotion_emoji} {emotion_name}",

            f"{emotion_confidence:.1f}%"
        )

        # =====================================
        # SENTIMENT
        # =====================================

        sentiment_scores = {

            "Позитивная": (
                features_df["sent_positive"].iloc[0],
                "😊"
            ),

            "Нейтральная": (
                features_df["sent_neutral"].iloc[0],
                "😐"
            ),

            "Негативная": (
                features_df["sent_negative"].iloc[0],
                "😠"
            )
        }

        dominant_sentiment = max(
            sentiment_scores,
            key=lambda x: sentiment_scores[x][0]
        )

        sentiment_value, sentiment_emoji = (
            sentiment_scores[dominant_sentiment]
        )

        summary_col2.metric(

            "Тональность",

            f"{sentiment_emoji} {dominant_sentiment}",

            f"{sentiment_value * 100:.1f}%"
        )

        # =====================================
        # TOXICITY
        # =====================================

        toxicity_score = max(

            features_df["tox_obscenity"].iloc[0],

            features_df["tox_threat"].iloc[0],

            features_df["tox_dangerous"].iloc[0]
        )

        if toxicity_score < 0.2:

            tox_label = "Безопасный"

            tox_emoji = "✅"

        elif toxicity_score < 0.5:

            tox_label = "Умеренный"

            tox_emoji = "⚠️"

        else:

            tox_label = "Токсичный"

            tox_emoji = "🚫"

        summary_col3.metric(

            "Токсичность",

            f"{tox_emoji} {tox_label}",

            f"{toxicity_score * 100:.1f}%"
        )

        # =====================================
        # EMOTIONAL INTENSITY
        # =====================================

        arousal = features_df["arousal"].iloc[0]

        if arousal < 0.35:

            arousal_label = "Низкая"

            arousal_emoji = "😴"

        elif arousal < 0.65:

            arousal_label = "Средняя"

            arousal_emoji = "⚡"

        else:

            arousal_label = "Высокая"

            arousal_emoji = "🔥"

        summary_col4.metric(

            "Эмоциональность",

            f"{arousal_emoji} {arousal_label}",

            f"{arousal * 100:.1f}%"
        )


        # =====================
        # OUTPUT
        # =====================

        st.divider()
        st.subheader("📈 Прогноз")

        col1, col2, col3 = st.columns(3)

        col1.metric("Класс", class_name)
        col2.metric("Уверенность", f"{confidence:.1f}%")
        col3.metric("High вероятность", f"{pred_probs[2]*100:.1f}%")


        # =====================
        # PROBABILITIES
        # =====================
        st.write("### 📊 Вероятности")

        prob_df = pd.DataFrame({
            "Класс": predictor.class_names,
            "Вероятность": pred_probs
        })

        st.dataframe(prob_df, hide_index=True)


        # =====================
        # EXPLANATIONS
        # =====================
        st.divider()
        st.subheader("🔍 Интерпретация (SHAP)")

        for exp in explanations:

            if exp["shap_value"] > 0:
                st.success(
                    f"{exp['emoji']} {exp['feature']} → {exp['impact']}"
                )
            else:
                st.error(
                    f"{exp['emoji']} {exp['feature']} → {exp['impact']}"
                )

        # =====================
        # RECOMMENDATIONS
        # =====================
        st.divider()
        st.subheader("💡 Рекомендации")

        for rec in recommendations:

            if rec["priority"] == "high":
                st.error(f"{rec['emoji']} {rec['title']}")

            elif rec["priority"] == "medium":
                st.warning(f"{rec['emoji']} {rec['title']}")

            else:
                st.info(f"{rec['emoji']} {rec['title']}")


    except ValidationError as e:
        st.warning(f"⚠️ {e}")

    except Exception as e:
        st.error(f"❌ Ошибка: {str(e)}")