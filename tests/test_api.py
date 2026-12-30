
import pytest
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert data["message"] == "Welcome to CyberShield API"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_name"] == "Random Forest"
    assert data["feature_count"] == 24
    assert data["model_version"] == "2.0-candidate"


def test_legitimate_url_prediction():
    response = client.post(
        "/predict",
        json={"url": "https://www.google.com"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["prediction"] == "Legitimate"
    assert data["label"] == 0
    assert data["model"] == "Random Forest"


def test_phishing_url_prediction():
    response = client.post(
        "/predict",
        json={
            "url": "http://secure-login-verify-account.xyz/login.php?user=12345"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["prediction"] == "Phishing"
    assert data["label"] == 1
    assert data["model"] == "Random Forest"


def test_invalid_url_rejected():
    response = client.post(
        "/predict",
        json={"url": "not-a-valid-url"}
    )

    assert response.status_code == 400


def test_unsupported_url_scheme():
    response = client.post(
        "/predict",
        json={"url": "ftp://example.com"}
    )

    assert response.status_code == 400


def test_missing_url_field():
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422
