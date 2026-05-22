from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from config import settings

MediaType = Literal["video", "image"]


@lru_cache(maxsize=1)
def load_meta() -> list[dict]:
    with (settings.DATA_DIR / "meta.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def _get_record_by_id(item_id: int) -> dict:
    for record in load_meta():
        if int(record["id"]) == int(item_id):
            return record
    raise KeyError(f"record not found: {item_id}")


def get_media_path(item_id: int, media_type: MediaType) -> Path:
    record = _get_record_by_id(item_id)
    filename = record[f"{media_type}_file"]
    return (settings.DATA_DIR / filename).resolve()


def get_video_path(item_id: int) -> Path:
    return get_media_path(item_id, "video")


def get_image_path(item_id: int) -> Path:
    return get_media_path(item_id, "image")
