import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaModel:
    """Local Ollama chat adapter."""

    def __init__(
        self,
        model: str = "qwen3:4b",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.last_metrics: dict[str, int | float] = {}

    def generate(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.last_metrics = {}

        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "format": schema,
            "options": {
                "temperature": 0,
                "num_ctx": 8192,
                "num_predict": 512,
            },
        }

        request = Request(
            url=f"{self.base_url}/api/chat",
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
            raise RuntimeError(f"Ollama HTTP error: {exc.code}") from exc

        except URLError as exc:
            raise RuntimeError(
                "Cannot connect to Ollama. Check whether its local server is running."
            ) from exc

        except TimeoutError as exc:
            raise RuntimeError("The local model request timed out.") from exc

        try:
            content = result["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "Ollama returned an invalid structured response."
            ) from exc

        if not isinstance(parsed, dict):
            raise TypeError("Expected a JSON object from the model.")

        # Capture performance metrics reported by Ollama.
        metric_fields = (
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "prompt_eval_count",
            "eval_duration",
            "eval_count",
        )

        self.last_metrics = {
            field: result[field]
            for field in metric_fields
            if type(result.get(field)) is int
        }

        # Ollama reports durations in nanoseconds.
        eval_duration = self.last_metrics.get("eval_duration", 0)
        eval_count = self.last_metrics.get("eval_count", 0)

        if eval_duration > 0:
            self.last_metrics["tokens_per_second"] = (
                eval_count / (eval_duration / 1_000_000_000)
            )

        return parsed
