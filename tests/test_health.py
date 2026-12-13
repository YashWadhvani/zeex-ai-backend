"""Tests for GET /api/health and CORS configuration."""

from fastapi.testclient import TestClient


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://localhost:3000"})

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["message"] == "Service is running."
    assert body["data"]["status"] == "healthy"
    assert body["data"]["database_status"] == "connected"
    assert body["data"]["stt_provider"] == "groq"
    assert body["data"]["stt_engine"] == "groq-whisper"
    assert body["data"]["stt_model"] == "whisper-large-v3"
    assert "stt_language" in body["data"]
    assert "llm_provider" in body["data"]
    assert "gemini_configured" in body["data"]
    assert "groq_configured" in body["data"]
    assert "groq_llm_model" in body["data"]
    assert "gemini_configured" in body["data"]
    assert "gemini_model" in body["data"]
    assert response.headers.get("access-control-allow-origin") == "*"
