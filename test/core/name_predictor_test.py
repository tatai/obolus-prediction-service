from unittest.mock import MagicMock, patch

import pytest

from core.models import NamePrediction
from core.name_predictor import NamePredictor
from core.training.input import NameTrainingInput, NameTrainingLabels


@pytest.fixture
def predictor(tmp_path):
    with patch("core.name_predictor.BASE_DIR", tmp_path), \
         patch("core.name_predictor.NORMALIZATION_MODEL_PATH", tmp_path / "model.bin"), \
         patch.object(NamePredictor, "_load"):
        p = NamePredictor.__new__(NamePredictor)
        p._model = None
        yield p


def test_when_no_model_then_returns_empty_prediction(predictor):
    result = predictor.predict("mercadona cizur")
    assert result == NamePrediction(names=[], places=[])


@patch("core.name_predictor.fasttext.train_supervised")
def test_train_returns_sample_count(mock_train, predictor):
    mock_train.return_value = MagicMock()
    inputs = [
        NameTrainingInput(text="mercadona", labels=NameTrainingLabels(name="Mercadona", place=None)),
        NameTrainingInput(text="dia supermercado", labels=NameTrainingLabels(name="Dia", place=None)),
        NameTrainingInput(text="eroski pamplona", labels=NameTrainingLabels(name="Eroski", place="Pamplona")),
    ]
    assert predictor.train(inputs) == 3


@patch("core.name_predictor.fasttext.train_supervised")
def test_train_writes_name_label(mock_train, predictor, tmp_path):
    mock_train.return_value = MagicMock()
    inputs = [NameTrainingInput(text="mercadona", labels=NameTrainingLabels(name="Mercadona", place=None))]
    predictor.train(inputs)

    training_files = list((tmp_path / "training" / "data").glob("training_name_*.txt"))
    assert len(training_files) == 1
    content = training_files[0].read_text()
    assert "__label__name_Mercadona" in content


@patch("core.name_predictor.fasttext.train_supervised")
def test_train_includes_place_label_when_present(mock_train, predictor, tmp_path):
    mock_train.return_value = MagicMock()
    inputs = [NameTrainingInput(text="eroski pamplona", labels=NameTrainingLabels(name="Eroski", place="Pamplona"))]
    predictor.train(inputs)

    training_files = list((tmp_path / "training" / "data").glob("training_name_*.txt"))
    content = training_files[0].read_text()
    assert "__label__place_Pamplona" in content


@patch("core.name_predictor.fasttext.train_supervised")
def test_train_omits_place_label_when_none(mock_train, predictor, tmp_path):
    mock_train.return_value = MagicMock()
    inputs = [NameTrainingInput(text="mercadona", labels=NameTrainingLabels(name="Mercadona", place=None))]
    predictor.train(inputs)

    training_files = list((tmp_path / "training" / "data").glob("training_name_*.txt"))
    content = training_files[0].read_text()
    assert "__label__place_" not in content
