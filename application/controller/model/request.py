from typing import Optional

from pydantic import BaseModel, Field, field_validator


class TrainingNameLabels(BaseModel):
    name: str = Field(..., min_length=1, description="Normalized name label (required)")
    place: Optional[str] = Field(None, min_length=1, description="Normalized place label (optional)")

    @field_validator('name', 'place')
    def validate_labels(cls, v):
        """Validate that labels are not empty or only whitespace"""
        if v is not None and (not v or v.strip() == ""):
            raise ValueError('Label cannot be empty')
        return v.strip() if v else None


class TrainingNameItem(BaseModel):
    text: str = Field(..., min_length=1, description="Transaction text to be normalized")
    labels: TrainingNameLabels = Field(..., description="Labels for normalization")

    @field_validator('text')
    def text_must_not_be_empty(cls, v):
        if not v or v.strip() == "":
            raise ValueError('Text cannot be empty')
        return v.strip()


class TrainName(BaseModel):
    data: list[TrainingNameItem] = Field(..., description="Training data items")

    @field_validator('data')
    def data_must_not_be_empty(cls, v):
        """Validate that data list is not empty"""
        if not v or len(v) == 0:
            raise ValueError('Training data cannot be empty')
        return v

class TrainCategoryItem(BaseModel):
    name: str = Field(..., min_length=1, description="Transaction text to be categorized")
    label: str = Field(..., min_length=1, description="Label for category")

    @field_validator('name')
    def name_must_not_be_empty(cls, v):
        if not v or v.strip() == "":
            raise ValueError('Name cannot be empty')
        return v.strip()

    @field_validator('label')
    def label_must_not_be_empty(cls, v):
        if not v or v.strip() == "":
            raise ValueError('Label cannot be empty')
        return v.strip()

class TrainCategory(BaseModel):
    data: list[TrainCategoryItem] = Field(..., description="Training data items")
