from __future__ import annotations

import os
from pathlib import Path


_ENV_FILE = Path(__file__).resolve().parent / ".env"


def _load_env_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (Path(__file__).resolve().parent / path).resolve()


_env = {**_load_env_file(_ENV_FILE), **os.environ}


class Settings:
    def __init__(self) -> None:
        self.ZILLIZ_URI = _env.get("ZILLIZ_URI", "")
        self.ZILLIZ_TOKEN = _env.get("ZILLIZ_TOKEN", "")
        self.COLLECTION_NAME = _env.get("COLLECTION_NAME", "")
        self.TOP_K = int(_env.get("TOP_K", "10"))
        self.MODEL_PATH = _resolve_path(_env.get("MODEL_PATH", "~/models/Qwen3-VL-Embedding-2B"))
        self.DATA_DIR = _resolve_path(_env.get("DATA_DIR", "../data"))


settings = Settings()
