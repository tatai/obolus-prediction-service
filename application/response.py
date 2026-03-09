from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    field: str = Field(..., alias="field", description="Field that caused the error")
    code: str = Field(..., alias="code", description="Error code")


class ErrorResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    errors: list[ErrorDetail] = Field(..., alias="errors", description="List of errors")
