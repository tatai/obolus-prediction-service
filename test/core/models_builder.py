from core import Label, NamePrediction
from test.builder import Builder


class LabelBuilder(Builder):
    def build(self, seed: int) -> Label:
        return Label(label=f"::label-{seed}::", confidence=seed / 100.0)


class TransactionPredictionBuilder:

    def build(self, count: int) -> NamePrediction:
        return NamePrediction(
            names=LabelBuilder().build_list(count),
            places=LabelBuilder().build_list(100 + count),
            categories=LabelBuilder().build_list(200 + count),
            overall_confidence=count / 100.0
        )
