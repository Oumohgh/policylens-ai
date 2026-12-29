from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.api import create_app
from app.generation import GenerationError


def test_api_lifespan_and_errors():
    pipeline = Mock()
    pipeline.retriever.search.return_value = []
    pipeline.ask.side_effect = GenerationError("sensitive provider message")
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        assert client.post("/api/v1/retrieve", json={"question": "Where?"}).json() == []
        assert client.post("/api/v1/ask", json={"question": "  "}).status_code == 422
        response = client.post("/api/v1/ask", json={"question": "Where?"})
        assert response.status_code == 503
        assert "sensitive" not in response.text
