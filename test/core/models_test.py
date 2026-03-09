from core.models import Label, NamePrediction, CategoryPrediction
from test.core.models_builder import LabelBuilder


class TestLabel:
    def test_given_values_then_return_them(self):
        label = Label(label="::label::", confidence=6.2)

        assert label.label == "::label::"
        assert label.confidence == 6.2

    def test_given_two_labels_when_have_same_values_then_are_equal(self):
        label1 = Label(label="::label::", confidence=7.2)
        label2 = Label(label="::label::", confidence=7.2)

        assert label1 == label2


class TestTransactionPrediction:
    def test_given_values_then_return_them(self):
        prediction = NamePrediction(names=LabelBuilder().build_list(3), places=LabelBuilder().build_list(6))

        assert prediction.names == LabelBuilder().build_list(3)
        assert prediction.places == LabelBuilder().build_list(6)

    def test_given_two_predictions_when_have_same_values_then_are_equal(self):
        prediction1 = NamePrediction(names=LabelBuilder().build_list(2), places=LabelBuilder().build_list(4))
        prediction2 = NamePrediction(names=LabelBuilder().build_list(2), places=LabelBuilder().build_list(4))

        assert prediction1 == prediction2


class TestCategoryPrediction:
    def test_given_values_then_return_them(self):
        prediction = CategoryPrediction(categories=LabelBuilder().build_list(2))

        assert prediction.categories == LabelBuilder().build_list(2)

    def test_given_two_predictions_when_have_same_values_then_are_equal(self):
        prediction1 = CategoryPrediction(categories=LabelBuilder().build_list(7))
        prediction2 = CategoryPrediction(categories=LabelBuilder().build_list(7))

        assert prediction1 == prediction2
