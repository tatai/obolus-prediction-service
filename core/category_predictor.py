import logging
from datetime import datetime
from pathlib import Path

import fasttext

from config.settings import BASE_DIR, CATEGORIZATION_MODEL_PATH
from core.models import Label, CategoryPrediction
from core.training.input import CategoryTrainingInput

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

    def train(self, inputs: list[CategoryTrainingInput]) -> int:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        training_file = BASE_DIR / "training" / "data" / f"training_category_{timestamp}.txt"
        training_file.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        with open(training_file, "w", encoding="utf-8") as f:
            for item in inputs:
                f.write(f"__label__{item.label} {item.name}\n")
                count += 1

        model = fasttext.train_supervised(
            input=str(training_file),
            lr=0.1, epoch=300, wordNgrams=2,
            dim=50, ws=3, minCount=1, minn=0, maxn=0, verbose=2,
        )
        CATEGORIZATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(CATEGORIZATION_MODEL_PATH))
        self._load()
        return count


category_predictor = CategoryPredictor()
