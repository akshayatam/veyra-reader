"""Persistent cache for document embedding matrices."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from veyra_reader.reader.document import Document


CACHE_FORMAT_VERSION = 1


class EmbeddingCache:
    """Content-addressed, version-aware embedding cache."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory).expanduser()

    def _path(
        self,
        document: Document,
        model: str,
        include_section: bool,
        texts: list[str],
    ) -> Path:
        # The exact indexed text is part of the cache identity.
        # This also detects changes in text construction.
        text_bytes = json.dumps(
            texts,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        text_digest = hashlib.sha256(
            text_bytes
        ).hexdigest()

        identity = {
            "format": CACHE_FORMAT_VERSION,
            "document_id": document.document_id,
            "document_version": document.version,
            "model": model,
            "include_section": include_section,
            "text_digest": text_digest,
        }

        identity_bytes = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        key = hashlib.sha256(
            identity_bytes
        ).hexdigest()

        return self.directory / f"{key}.npz"

    def load(
        self,
        document: Document,
        *,
        model: str,
        include_section: bool,
        texts: list[str],
    ) -> NDArray[np.float32] | None:
        """Return cached vectors, or None on a miss/invalid cache."""
        path = self._path(
            document, model, include_section, texts
        )

        if not path.is_file():
            return None

        try:
            with np.load(
                path, allow_pickle=False
            ) as archive:
                vectors = np.asarray(
                    archive["vectors"],
                    dtype=np.float32,
                )

            if vectors.ndim != 2:
                return None

            if vectors.shape[0] != len(texts):
                return None

            if vectors.shape[1] == 0:
                return None

            if not np.isfinite(vectors).all():
                return None

            norms = np.linalg.norm(
                vectors, axis=1
            )

            if not np.isfinite(norms).all():
                return None

            if np.any(norms == 0):
                return None

            return vectors

        except (
            OSError,
            ValueError,
            KeyError,
            EOFError,
            BadZipFile,
        ):
            # Treat a corrupted or incomplete cache as a miss.
            return None

    def save(
        self,
        document: Document,
        *,
        model: str,
        include_section: bool,
        texts: list[str],
        vectors: NDArray[np.float32],
    ) -> Path:
        """Atomically publish a validated embedding matrix."""
        matrix = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if (
            matrix.ndim != 2
            or matrix.shape[0] != len(texts)
            or matrix.shape[1] == 0
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Invalid embedding matrix")

        norms = np.linalg.norm(
            matrix, axis=1
        )

        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding norms")

        path = self._path(
            document, model, include_section, texts
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Temporary file is in the destination directory,
        # allowing atomic replacement on the same filesystem.
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".npz",
                prefix=".veyra-",
                dir=self.directory,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)

                np.savez_compressed(
                    temporary,
                    vectors=matrix,
                )

                temporary.flush()
                os.fsync(temporary.fileno())

            os.replace(temporary_path, path)

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

        return path
