from typing import Any, Protocol


class LanguageModel(Protocol):
    """A model capable of returning structured responses."""

    def generate(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]: ...
