from fastapi import APIRouter, status

from application.controller.model.request import TrainName as TrainNameRequest, TrainCategory as TrainCategoryRequest
from application.controller.model.response import TrainName as TrainNameResponse, TrainCategory as TrainCategoryResponse
from core.name_predictor import name_predictor
from core.category_predictor import category_predictor
from core.training.input import NameTrainingInput, NameTrainingLabels, CategoryTrainingInput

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

    return TrainNameResponse(samples_count=name_predictor.train(training_data))


@router.post(
    "/models/category",
    response_model=TrainCategoryResponse,
    status_code=status.HTTP_200_OK,
    summary="Train category model",
    description="Train the category model with provided training data"
)
async def train_normalization(request: TrainCategoryRequest) -> TrainCategoryResponse:
    training_data = [CategoryTrainingInput(name=item.name, label=item.label) for item in request.data]

    return TrainCategoryResponse(samples_count=category_predictor.train(training_data))
