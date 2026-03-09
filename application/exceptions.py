"""
Custom exception handlers for API validation errors
"""

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from application.response import ErrorResponse, ErrorDetail


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Handle validation errors and return custom error format

    Args:
        request: FastAPI request object
        exc: Validation exception

    Returns:
        JSONResponse with custom error format
    """
    errors = []

    for error in exc.errors():
        # Get the field name from the error location
        field = error["loc"][-1] if error["loc"] else "unknown"
        error_type = error["type"]

        # Map pydantic error types to our custom codes
        code_mapping = {
            "missing": "required",
            "string_type": "invalid_type",
            "value_error": "invalid_value",
            "string_too_short": "min_length",
            "type_error.none.not_allowed": "required"
        }

        code = code_mapping.get(error_type, error_type)
        message = error.get("msg")

        errors.append(ErrorDetail(
            field=str(field),
            code=code,
        ))

    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(errors=errors).model_dump(by_alias=True)
    )
