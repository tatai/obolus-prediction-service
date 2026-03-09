from core.model_loader import model_loader
from core.models import Label, NamePrediction, CategoryPrediction


def parse_name_labels(labels: list[str], confidences: list[float]) -> list[Label]:
    return [Label(label=label.replace('__label__name_', ''), confidence=confidence)
            for label, confidence in zip(labels, confidences) if label.startswith("__label__name_")]


def parse_place_labels(labels: list[str], confidences: list[float]) -> list[Label]:
    return [Label(label=label.replace('__label__place_', ''), confidence=confidence)
            for label, confidence in zip(labels, confidences) if label.startswith("__label__place_")]


def parse_category_labels(labels: list[str], confidences: list[float]) -> list[Label]:
    return [Label(label=label.replace('__label__', ''), confidence=confidence)
            for label, confidence in zip(labels, confidences)]


def predict_name(text: str) -> NamePrediction:
    model = model_loader.get_name_model()

    labels, confidences = model.predict(text, k=5)

    return NamePrediction(
        names=parse_name_labels(labels, confidences),
        places=parse_place_labels(labels, confidences),
    )


def predict_category(name: str) -> CategoryPrediction:
    model = model_loader.get_categorization_model()
    labels, confidences = model.predict(name, k=3)

    return CategoryPrediction(
        categories=parse_category_labels(labels, confidences)
    )
