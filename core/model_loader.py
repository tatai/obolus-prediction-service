import logging
from pathlib import Path

import fasttext

from config.settings import NORMALIZATION_MODEL_PATH, CATEGORIZATION_MODEL_PATH

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    _name_model = None
    _categorization_model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        self._load_name_model()
        self._load_category_model()

    def reload_name_model(self):
        logger.info("Reloading name model...")
        self._load_name_model()
        logger.info("Name model reloaded successfully")

    def reload_category_model(self):
        logger.info("Reloading categorization model...")
        self._load_category_model()
        logger.info("Categorization model reloaded successfully")

    def get_name_model(self):
        return self._name_model

    def get_categorization_model(self):
        return self._categorization_model

    def _load_name_model(self):
        logger.info("Loading name model...")
        if not Path(NORMALIZATION_MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Normalization model not found: {NORMALIZATION_MODEL_PATH}"
            )

        self._name_model = fasttext.load_model(str(NORMALIZATION_MODEL_PATH))
        logger.info("Name model loaded successfully")

    def _load_category_model(self):
        logger.info("Loading category model...")
        if not Path(CATEGORIZATION_MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Categorization model not found: {CATEGORIZATION_MODEL_PATH}"
            )

        self._categorization_model = fasttext.load_model(str(CATEGORIZATION_MODEL_PATH))
        logger.info("Category model loaded successfully")


model_loader = ModelLoader()
