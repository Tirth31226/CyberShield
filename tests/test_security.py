
from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_javascript_scheme_rejected():
    response = client.post(
        "/predict",
        json={"url": "javascript:alert(1)"}
    )

    assert response.status_code == 400


def test_data_scheme_rejected():
    response = client.post(
        "/predict",
        json={"url": "data:text/html,<script>alert(1)</script>"}
    )

    assert response.status_code == 400


def test_file_scheme_rejected():
    response = client.post(
        "/predict",
        json={"url": "file:///etc/passwd"}
    )

    assert response.status_code == 400


def test_malformed_http_url_rejected():
    response = client.post(
        "/predict",
        json={"url": "http://"}
    )

    assert response.status_code == 400


def test_very_long_url_rejected():
    response = client.post(
        "/predict",
        json={"url": "https://example.com/" + ("a" * 10000)}
    )

    assert response.status_code == 422


def test_extra_json_field_rejected():
    response = client.post(
        "/predict",
        json={
            "url": "https://www.google.com",
            "unexpected_field": "test"
        }
    )

    assert response.status_code == 422

def test_url_with_internal_whitespace_rejected():
    response = client.post(
        "/predict",
        json={"url": "https://google .com"}
    )

    assert response.status_code == 400


def test_url_with_newline_rejected():
    response = client.post(
        "/predict",
        json={"url": "https://google.com\n"}
    )

    assert response.status_code == 400


def test_url_with_tab_rejected():
    response = client.post(
        "/predict",
        json={"url": "https://google.com\t"}
    )

    assert response.status_code == 400

def test_x_content_type_options_header():
    response = client.get("/")

    assert response.headers["x-content-type-options"] == "nosniff"


def test_x_frame_options_header():
    response = client.get("/")

    assert response.headers["x-frame-options"] == "DENY"


def test_referrer_policy_header():
    response = client.get("/")

    assert (
        response.headers["referrer-policy"]
        == "strict-origin-when-cross-origin"
    )


def test_permissions_policy_header():
    response = client.get("/")

    assert (
        response.headers["permissions-policy"]
        == "camera=(), microphone=(), geolocation=()"
    )


def test_cache_control_header():
    response = client.get("/")

    assert response.headers["cache-control"] == "no-store"