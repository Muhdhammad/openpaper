import uuid
from hashlib import sha256
import json
from pathlib import Path

def get_uuid():
    return str(uuid.uuid4())

def batch_iterate(lst, batch_size):
    """Yield batches from a list."""
    for i in range(0, len(lst), batch_size):
        yield lst[i: i + batch_size]


def file_sha256(path: Path) -> str:
    """Hash a file in 1 MiB blocks without coercing the caller's path object."""
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomically(path: Path, payload: dict, *, ensure_ascii: bool = True) -> None:
    """Write indented UTF-8 JSON to a sibling temporary file, then replace.

    Keep write/replace failures visible and leave any temporary file in place;
    callers retain control over directories and completion-marker lifetimes.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=ensure_ascii),
        encoding="utf-8",
    )
    temporary.replace(path)
