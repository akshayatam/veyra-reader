import json
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from numpy.typing import NDArray


class EmbeddingModel(Protocol):
    def embed(
        self, texts: list[str]
    ) -> NDArray[np.float32]:
        ...


class OllamaEmbeddings:
    """Batch embedding generation using a local Ollama server."""

    def __init__(
        self,
        model: str = "embeddinggemma",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed(
        self, texts: list[str]
    ) -> NDArray[np.float32]:
        if not texts:
            raise ValueError("Cannot embed an empty batch")

        payload = {
            "model": self.model,
            "input": texts,
            "truncate": False,
        }

        request = Request(
            url=f"{self.base_url}/api/embed",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                result = json.load(response)

        except HTTPError as exc:
            raise RuntimeError(
                f"Ollama embedding HTTP error: {exc.code}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Ollama embedding request failed"
            ) from exc

        try:
            vectors = np.asarray(
                result["embeddings"],
                dtype=np.float32,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(
                "Invalid Ollama embedding response"
            ) from exc

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
        ):
            raise RuntimeError(
                "Embedding response has invalid dimensions or values"
            )

        norms = np.linalg.norm(
            vectors, axis=1, keepdims=True
        )

        if np.any(norms == 0):
            raise RuntimeError("Model returned a zero vector")

        return vectors / norms
