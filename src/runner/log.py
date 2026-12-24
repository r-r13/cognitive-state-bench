"""Append-only JSONL logs that survive a crash."""

import json
import os
from pathlib import Path


def recover_log(path: Path) -> list[dict]:
    """Read a log, first cutting off a last line that a crash left half-written."""
    if not path.exists():
        return []
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    if len(complete) < len(data):
        with path.open("r+b") as file:
            file.truncate(len(complete))
    records = []
    for number, line in enumerate(complete.split(b"\n")[:-1], start=1):
        try:
            records.append(json.loads(line))
        except ValueError as error:
            raise ValueError(f"{path} line {number} is not valid JSON") from error
    return records


def append_record(path: Path, record: dict) -> None:
    """Write one record and force it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()
        os.fsync(file.fileno())
