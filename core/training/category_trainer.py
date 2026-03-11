import logging
from datetime import datetime

import fasttext

from config.settings import BASE_DIR, CATEGORIZATION_MODEL_PATH
from core.category_predictor import category_predictor
from core.training.input import CategoryTrainingInput

logger = logging.getLogger(__name__)


def _generate_training_file_name() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return BASE_DIR / "training" / "data" / f"training_category_{timestamp}.txt"


def _format_training_line(item: CategoryTrainingInput) -> str:
    return f"__label__{item.label} {item.name}"


def _add_input_to_file(training_file_name: str, data: list[CategoryTrainingInput]) -> int:
    counter = 0
    with open(training_file_name, 'w', encoding='utf-8') as file:
        for item in data:
            counter += 1
            file.write(f'{_format_training_line(item)}\n')

    return counter


def train_category_model(inputs: list[CategoryTrainingInput]) -> int:
    training_file_name = _generate_training_file_name()
    training_file_name.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training file created: {training_file_name}")

    num_samples = _add_input_to_file(training_file_name, inputs)
    logger.info(f"Training category model with {num_samples} samples")

    logger.info("Starting model training...")
    model = fasttext.train_supervised(
        input=str(training_file_name),
        lr=0.1,
        epoch=300,
        wordNgrams=2,
        dim=50,
        ws=3,
        minCount=1,
        minn=0,
        maxn=0,
        verbose=2,
    )

    CATEGORIZATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model.save_model(str(CATEGORIZATION_MODEL_PATH))
    logger.info(f"Model saved at: {CATEGORIZATION_MODEL_PATH}")

    category_predictor.reload()

    return num_samples
