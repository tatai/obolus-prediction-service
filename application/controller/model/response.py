from pydantic import BaseModel, Field


class TrainName(BaseModel):
    samples_count: int = Field(..., description="Number of training samples")


class TrainCategory(BaseModel):
    samples_count: int = Field(..., description="Number of training samples")
