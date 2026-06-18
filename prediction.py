import os
import json
import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from typing import Tuple


logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "xgboost_final.json"
)

FEATURE_COLUMNS_PATH = os.path.join(
    BASE_DIR,
    "model",
    "feature_columns.json"
)


class EngagementPredictor:

    def __init__(self):

        logger.info(
            "🚀 Инициализация EngagementPredictor"
        )

        self.model = self._load_model()

        self.feature_columns = (
            self._load_feature_columns()
        )

        self.class_names = [
            "Low",
            "Medium",
            "High"
        ]

        logger.info(
            "✅ EngagementPredictor готов"
        )

    # =========================================
    # LOAD MODEL
    # =========================================
    def _load_model(self):

        if not os.path.exists(MODEL_PATH):

            raise FileNotFoundError(
                f"Модель не найдена: {MODEL_PATH}"
            )

        try:

            model = xgb.XGBClassifier()

            model.load_model(MODEL_PATH)

            # multiclass fix
            model.n_classes_ = 3

            logger.info(
                "✅ XGBoost модель загружена"
            )

            return model

        except Exception as e:

            logger.exception(
                "❌ Ошибка загрузки модели"
            )

            raise e

    # =========================================
    # LOAD FEATURE COLUMNS
    # =========================================
    def _load_feature_columns(self):

        if not os.path.exists(
            FEATURE_COLUMNS_PATH
        ):

            raise FileNotFoundError(
                "feature_columns.json "
                "не найден"
            )

        try:

            with open(
                FEATURE_COLUMNS_PATH,
                "r",
                encoding="utf-8"
            ) as f:

                columns = json.load(f)

            logger.info(
                f"✅ Загружено "
                f"{len(columns)} признаков"
            )

            return columns

        except Exception as e:

            logger.exception(
                "❌ Ошибка загрузки "
                "feature columns"
            )

            raise e

    # =========================================
    # PREPARE FEATURES
    # =========================================
    def _prepare_features(
        self,
        features_df: pd.DataFrame
    ) -> pd.DataFrame:

        logger.info(
            "🔧 Подготовка признаков"
        )

        if not isinstance(
            features_df,
            pd.DataFrame
        ):

            raise ValueError(
                "features_df должен быть "
                "pandas DataFrame"
            )

        if features_df.empty:

            raise ValueError(
                "Передан пустой DataFrame"
            )

        # =====================================
        # FEATURE ORDER
        # =====================================

        missing_features = [

            col

            for col in self.feature_columns

            if col not in features_df.columns
        ]

        if missing_features:

            raise ValueError(
                f"Отсутствуют признаки: "
                f"{missing_features}"
            )

        features_df = (
            features_df[self.feature_columns]
        )

        logger.info(
            "✅ Признаки успешно подготовлены"
        )

        return features_df

    # =========================================
    # PREDICT
    # =========================================
    def predict(
        self,
        features_df: pd.DataFrame
    ) -> Tuple[int, np.ndarray]:

        logger.info(
            "📈 Запуск predict()"
        )

        try:

            features_df = (
                self._prepare_features(
                    features_df
                )
            )

            pred_probs = (
                self.model.predict_proba(
                    features_df
                )
            )

            if pred_probs.ndim != 2:

                raise ValueError(
                    "predict_proba "
                    "вернул неверную форму"
                )

            pred_probs = pred_probs[0]

            pred_class = int(
                np.argmax(pred_probs)
            )

            logger.info(
                f"🎯 Prediction: "
                f"{self.class_names[pred_class]}"
            )

            return pred_class, pred_probs

        except Exception as e:

            logger.exception(
                "❌ Ошибка predict()"
            )

            raise e