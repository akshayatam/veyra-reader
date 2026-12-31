import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from veyra_reader.reader.document import Document


class ReadingStateStore:
    def __init__(self, path: Path):
        self.path = path

    def _read(self) -> dict:
        if not self.path.exists():
            return {}

        return json.loads(self.path.read_text("utf-8"))

    def load(self, document: Document) -> int:
        data = self._read()
        entry = data.get(document.document_id, {})

        # Avoid resuming into a changed document.
        if entry.get("version") != document.version:
            return 0

        index = entry.get("sentence_index", 0)

        if type(index) is not int:
            return 0

        return max(0, min(index, len(document.segments)))

    def save(
        self,
        document: Document,
        sentence_index: int,
    ) -> None:
        if not 0 <= sentence_index <= len(document.segments):
            raise ValueError("Invalid sentence index")

        data = self._read()
        data[document.document_id] = {
            "title": document.title,
            "version": document.version,
            "sentence_index": sentence_index,
            "completed": sentence_index == len(document.segments),
        }

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Atomic replacement reduces the risk of partial JSON.
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.path.parent,
            delete=False,
        ) as temp:
            json.dump(data, temp, indent=2)
            temp.flush()
            os.fsync(temp.fileno())
            temporary_path = Path(temp.name)

        os.replace(temporary_path, self.path)
