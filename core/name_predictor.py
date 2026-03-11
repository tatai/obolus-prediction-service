import logging
from datetime import datetime
from pathlib import Path

import fasttext

from config.settings import BASE_DIR, NORMALIZATION_MODEL_PATH
from core.models import Label, NamePrediction
from core.training.input import NameTrainingInput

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

    def train(self, inputs: list[NameTrainingInput]) -> int:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        training_file = BASE_DIR / "training" / "data" / f"training_name_{timestamp}.txt"
        training_file.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        with open(training_file, "w", encoding="utf-8") as f:
            for item in inputs:
                parts = [f"__label__name_{item.labels.name}"]
                if item.labels.place:
                    parts.append(f"__label__place_{item.labels.place}")
                parts.append(item.text)
                f.write(" ".join(parts) + "\n")
                count += 1

        model = fasttext.train_supervised(
            input=str(training_file),
            lr=0.1, epoch=300, wordNgrams=2, loss="ova",
            dim=50, ws=3, minCount=1, minn=0, maxn=0, verbose=2,
        )
        NORMALIZATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(NORMALIZATION_MODEL_PATH))
        self._load()
        return count


name_predictor = NamePredictor()
