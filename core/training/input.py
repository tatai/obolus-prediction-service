from dataclasses import dataclass
from typing import Optional


@dataclass
class NameTrainingLabels:
    name: str
    place: Optional[str]


@dataclass
class NameTrainingInput:
    text: str
    labels: NameTrainingLabels


@dataclass
class CategoryTrainingInput:
    name: str
    label: str
