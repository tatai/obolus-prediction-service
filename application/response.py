from typing import Optional

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    field: str = Field(..., description="Field that caused the error")
    code: str = Field(..., description="Error code")


class ErrorResponse(BaseModel):
    errors: list[ErrorDetail] = Field(..., description="List of errors")
