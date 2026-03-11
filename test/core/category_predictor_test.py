from unittest.mock import MagicMock, patch

import pytest

from core.category_predictor import CategoryPredictor
from core.models import CategoryPrediction
from core.training.input import CategoryTrainingInput


@pytest.fixture
def predictor(tmp_path):
    with patch("core.category_predictor.BASE_DIR", tmp_path), \
         patch("core.category_predictor.CATEGORIZATION_MODEL_PATH", tmp_path / "model.bin"), \
         patch.object(CategoryPredictor, "_load"):
        p = CategoryPredictor.__new__(CategoryPredictor)
        p._model = None
        yield p


def test_when_no_model_then_returns_empty_prediction(predictor):
    result = predictor.predict("Mercadona")
    assert result == CategoryPrediction(categories=[])


@patch("core.category_predictor.fasttext.train_supervised")
def test_train_returns_sample_count(mock_train, predictor):
    mock_train.return_value = MagicMock()
    inputs = [
        CategoryTrainingInput(name="Mercadona", label="groceries"),
        CategoryTrainingInput(name="Netflix", label="entertainment"),
    ]
    assert predictor.train(inputs) == 2


@patch("core.category_predictor.fasttext.train_supervised")
def test_train_writes_label_format(mock_train, predictor, tmp_path):
    mock_train.return_value = MagicMock()
    inputs = [CategoryTrainingInput(name="Mercadona", label="groceries")]
    predictor.train(inputs)

    training_files = list((tmp_path / "training" / "data").glob("training_category_*.txt"))
    assert len(training_files) == 1
    content = training_files[0].read_text()
    assert "__label__groceries Mercadona" in content
