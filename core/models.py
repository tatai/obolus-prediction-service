from dataclasses import dataclass


@dataclass
class Label:
    label: str
    confidence: float


@dataclass
class NamePrediction:
    names: list[Label]
    places: list[Label]


@dataclass
class CategoryPrediction:
    categories: list[Label]
