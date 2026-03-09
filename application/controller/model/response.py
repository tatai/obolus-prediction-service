from pydantic import BaseModel, ConfigDict, Field


class TrainName(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    samples_count: int = Field(..., alias="samplesCount", description="Number of training samples")


class TrainCategory(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    samples_count: int = Field(..., alias="samplesCount", description="Number of training samples")
