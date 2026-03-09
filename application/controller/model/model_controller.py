from fastapi import APIRouter, status

from application.controller.model.request import TrainName as TrainNameRequest, TrainCategory as TrainCategoryRequest
from application.controller.model.response import TrainName as TrainNameResponse, TrainCategory as TrainCategoryResponse
from core.training import train_name_model, NameTrainingInput
from core.training.category_trainer import train_category_model
from core.training.input import NameTrainingLabels, CategoryTrainingInput

router = APIRouter(tags=["models"])


@router.post(
    "/models/name",
    response_model=TrainNameResponse,
    status_code=status.HTTP_200_OK,
    summary="Train normalization model",
    description="Train the name model with provided training data"
)
async def train_normalization(request: TrainNameRequest) -> TrainNameResponse:
    training_data = [
        NameTrainingInput(text=item.text, labels=NameTrainingLabels(name=item.labels.name, place=item.labels.place))
        for item in request.data]

    return TrainNameResponse(samples_count=train_name_model(training_data))


@router.post(
    "/models/category",
    response_model=TrainCategoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Train category model",
    description="Train the category model with provided training data"
)
async def train_normalization(request: TrainCategoryRequest) -> TrainCategoryResponse:
    training_data = [CategoryTrainingInput(name=item.name, label=item.label) for item in request.data]

    return TrainCategoryResponse(samples_count=train_category_model(training_data))
