import logging
from pathlib import Path

import fasttext

from config.settings import NORMALIZATION_MODEL_PATH
from core.models import Label, NamePrediction

logger = logging.getLogger(__name__)


class NamePredictor:
    def __init__(self):
        self._model = None
        self._load()

    def _load(self):
        if not Path(NORMALIZATION_MODEL_PATH).exists():
            logger.warning(f"Normalization model not found: {NORMALIZATION_MODEL_PATH}")
            return
        logger.info("Loading name model...")
        self._model = fasttext.load_model(str(NORMALIZATION_MODEL_PATH))
        logger.info("Name model loaded successfully")

    def reload(self):
        logger.info("Reloading name model...")
        self._load()
        logger.info("Name model reloaded successfully")

    def predict(self, text: str) -> NamePrediction:
        if self._model is None:
            return NamePrediction(names=[], places=[])

        labels, confidences = self._model.predict(text, k=5)

        names = [
            Label(label=label.replace("__label__name_", ""), confidence=confidence)
            for label, confidence in zip(labels, confidences)
            if label.startswith("__label__name_")
        ]
        places = [
            Label(label=label.replace("__label__place_", ""), confidence=confidence)
            for label, confidence in zip(labels, confidences)
            if label.startswith("__label__place_")
        ]

        return NamePrediction(names=names, places=places)


name_predictor = NamePredictor()
