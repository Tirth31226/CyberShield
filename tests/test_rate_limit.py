from fastapi.testclient import TestClient

from backend.main import app


# Use a separate client IP so other tests have an independent rate limit.
client = TestClient(
    app,
    client=("198.51.100.10", 12345)
)


def test_rate_limit_exceeded():
    url = "https://www.google.com"

    # First 30 requests should be allowed.
    for _ in range(30):
        response = client.post(
            "/predict",
            json={"url": url}
        )
        assert response.status_code == 200

    # 31st request should be blocked.
    response = client.post(
        "/predict",
        json={"url": url}
    )

    assert response.status_code == 429