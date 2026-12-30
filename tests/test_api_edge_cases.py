
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_empty_url():
    response = client.post(
        "/predict",
        json={"url": ""}
    )

    assert response.status_code == 422


def test_whitespace_url():
    response = client.post(
        "/predict",
        json={"url": "   "}
    )

    assert response.status_code == 400


def test_url_without_http_scheme():
    response = client.post(
        "/predict",
        json={"url": "www.google.com"}
    )

    assert response.status_code == 400


def test_localhost_url():
    response = client.post(
        "/predict",
        json={"url": "http://localhost"}
    )

    assert response.status_code == 200


def test_url_with_port():
    response = client.post(
        "/predict",
        json={"url": "http://example.com:8080/login"}
    )

    assert response.status_code == 200


def test_url_with_query_parameters():
    response = client.post(
        "/predict",
        json={
            "url": "https://example.com/login?user=123&next=home"
        }
    )

    assert response.status_code == 200


def test_non_string_url():
    response = client.post(
        "/predict",
        json={"url": 12345}
    )

    assert response.status_code == 422
