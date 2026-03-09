from pydantic import BaseModel, ConfigDict, Field, field_validator


class NamePrediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    text: str = Field(..., alias="text", min_length=1, description="Transaction description text")

    @field_validator('text')
    def text_must_not_be_empty(cls, v):
        if not v or v.strip() == "":
            raise ValueError('Text cannot be empty')
        return v.strip()


class CategoryPrediction(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name_label: str = Field(..., alias="nameLabel", min_length=1, description="Name label of the normalized transaction")

    @field_validator('name_label')
    def name_label_must_not_be_empty(cls, v):
        if not v or v.strip() == "":
            raise ValueError('Name label cannot be empty')
        return v.strip()
