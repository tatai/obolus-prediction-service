from pydantic import BaseModel, Field


class LabelConfidence(BaseModel):
    label: str = Field(..., description="Predicted label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0 and 1")


class NamePrediction(BaseModel):
    names: list[LabelConfidence] = Field(..., description="Predicted names")
    places: list[LabelConfidence] = Field(None, description="Predicted places")


class CategoryPrediction(BaseModel):
    categories: list[LabelConfidence] = Field(..., description="Predicted categories")
