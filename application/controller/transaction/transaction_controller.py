from fastapi import APIRouter, status

from application.controller.transaction.request import NamePrediction as NamePredictionRequest, \
    CategoryPrediction as CategoryPredictionRequest
from application.controller.transaction.response import NamePrediction as NamePredictionResponse, LabelConfidence, \
    CategoryPrediction as CategoryPredictionResponse
from core.prediction.predictor import predict_name, predict_category

router = APIRouter(tags=["transactions"])


@router.post(
    "/transactions/name/predict",
    response_model=NamePredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict transaction name",
    description="Predict normalized name and place for a transaction text"
)
async def name_predict(request: NamePredictionRequest) -> NamePredictionResponse:
    predictions = predict_name(request.text)

    return NamePredictionResponse(
        names=[LabelConfidence(label=name.label, confidence=name.confidence) for name in predictions.names],
        places=[LabelConfidence(label=place.label, confidence=place.confidence) for place in predictions.places],
    )


@router.post(
    "/transactions/category/predict",
    response_model=CategoryPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict transaction category",
    description="Predict a category for a normalized transaction name"
)
async def category_predict(request: CategoryPredictionRequest) -> CategoryPredictionResponse:
    predictions = predict_category(request.name_label)

    return CategoryPredictionResponse(
        categories=[LabelConfidence(label=category.label, confidence=category.confidence)
                    for category in predictions.categories],
    )
