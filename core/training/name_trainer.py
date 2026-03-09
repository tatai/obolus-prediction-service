import logging
from datetime import datetime

import fasttext

from config.settings import NORMALIZATION_MODEL_PATH, BASE_DIR
from core.model_loader import model_loader
from core.training.input import NameTrainingInput

logger = logging.getLogger(__name__)


def _generate_training_file_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return BASE_DIR / "training" / "data" / f"training_name_{timestamp}.txt"


def _format_training_line(item: NameTrainingInput) -> str:
    label_parts = [f"__label__name_{item.labels.name}"]
    if item.labels.place:
        label_parts.append(f"__label__place_{item.labels.place}")
    label_parts.append(item.text)

    return " ".join(label_parts)


def _add_input_to_file(training_file_name: str, data: list[NameTrainingInput]) -> int:
    counter = 0
    with open(training_file_name, 'w', encoding='utf-8') as file:
        for item in data:
            counter += 1
            file.write(f'{_format_training_line(item)}\n')

    return counter


def train_name_model(inputs: list[NameTrainingInput]) -> int:
    training_file_name = _generate_training_file_name()
    training_file_name.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training file created: {training_file_name}")

    num_samples = _add_input_to_file(training_file_name, inputs)
    logger.info(f"Training name model with {num_samples} samples")

    logger.info("Starting model training...")
    model = fasttext.train_supervised(
        input=str(training_file_name),
        lr=0.1,
        epoch=300,
        wordNgrams=2,
        loss='ova',  # One-vs-all (required for multi-label)
        dim=50,
        ws=3,
        minCount=1,
        minn=0,
        maxn=0,
        verbose=2,
    )

    NORMALIZATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(str(NORMALIZATION_MODEL_PATH))
    logger.info(f"Model saved at: {NORMALIZATION_MODEL_PATH}")

    model_loader.reload_name_model()

    return num_samples
