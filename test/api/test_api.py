"""
Basic API tests
"""

from fastapi.testclient import TestClient
from application.app import app

client = TestClient(app)


def test_health_check():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_success():
    """Test successful prediction"""
    response = client.post(
        "/transactions/predict",
        json={"text": "::text::"}
    )
    assert response.status_code == 200
    data = response.json()

    # Check response structure
    assert "name" in data
    assert "category" in data
    assert "overall_confidence" in data

    # Check name structure
    assert "label" in data["name"]
    assert "confidence" in data["name"]

    # Check category structure
    assert "label" in data["category"]
    assert "confidence" in data["category"]

    # Check confidence ranges
    assert 0.0 <= data["name"]["confidence"] <= 1.0
    assert 0.0 <= data["category"]["confidence"] <= 1.0
    assert 0.0 <= data["overall_confidence"] <= 1.0


def test_predict_with_place():
    """Test prediction that includes place"""
    response = client.post(
        "/transactions/predict",
        json={"text": "eroski pamplona"}
    )
    assert response.status_code == 200
    data = response.json()

    # Check that place is present
    assert "place" in data
    if data["place"] is not None:
        assert "label" in data["place"]
        assert "confidence" in data["place"]


def test_predict_missing_text():
    """Test error when text field is missing"""
    response = client.post(
        "/transactions/predict",
        json={}
    )
    assert response.status_code == 400
    data = response.json()
    data = response.json()

    # Check error structure
    assert "errors" in data
    assert len(data["errors"]) > 0
    assert data["errors"][0]["field"] == "text"
    assert data["errors"][0]["code"] == "required"


def test_predict_empty_text():
    """Test error when text is empty string"""
    response = client.post(
        "/transactions/predict",
        json={"text": ""}
    )
    assert response.status_code == 400
    data = response.json()

    # Check error structure
    assert "errors" in data
    assert len(data["errors"]) > 0


def test_predict_invalid_type():
    """Test error when text is not a string"""
    response = client.post(
        "/transactions/predict",
        json={"text": 123}
    )
    assert response.status_code == 400
    data = response.json()

    # Check error structure
    assert "errors" in data
    assert len(data["errors"]) > 0
    assert data["errors"][0]["code"] == "invalid_type"