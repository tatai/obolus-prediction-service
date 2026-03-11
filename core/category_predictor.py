import logging
from pathlib import Path

import fasttext

from config.settings import CATEGORIZATION_MODEL_PATH
from core.models import Label, CategoryPrediction

logger = logging.getLogger(__name__)


class CategoryPredictor:
    def __init__(self):
        self._model = None
        self._load()

    def _load(self):
        if not Path(CATEGORIZATION_MODEL_PATH).exists():
            logger.warning(f"Categorization model not found: {CATEGORIZATION_MODEL_PATH}")
            return
        logger.info("Loading category model...")
        self._model = fasttext.load_model(str(CATEGORIZATION_MODEL_PATH))
        logger.info("Category model loaded successfully")

    def reload(self):
        logger.info("Reloading category model...")
        self._load()
        logger.info("Category model reloaded successfully")

    def predict(self, name: str) -> CategoryPrediction:
        if self._model is None:
            return CategoryPrediction(categories=[])

        labels, confidences = self._model.predict(name, k=3)

        categories = [
            Label(label=label.replace("__label__", ""), confidence=confidence)
            for label, confidence in zip(labels, confidences)
        ]

        return CategoryPrediction(categories=categories)


category_predictor = CategoryPredictor()
