from pydantic import BaseModel, ConfigDict, Field


class LabelConfidence(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    label: str = Field(..., alias="label", description="Predicted label")
    confidence: float = Field(..., alias="confidence", ge=0.0, le=1.0, description="Confidence score between 0 and 1")


class NamePrediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    names: list[LabelConfidence] = Field(..., alias="names", description="Predicted names")
    places: list[LabelConfidence] = Field(None, alias="places", description="Predicted places")


class CategoryPrediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    categories: list[LabelConfidence] = Field(..., alias="categories", description="Predicted categories")
