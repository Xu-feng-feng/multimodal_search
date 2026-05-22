from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from config import settings
from dataset import load_meta
from encoder import Encoder

QueryModality = Literal["text", "image", "video"]

_ENCODER = Encoder()
_CLIENT = None

_META_BY_VIDEO = {
    str(Path(record["video_file"])).lstrip("./"): record for record in load_meta()
}


def _resolve_path(rel_path: str) -> str:
    path = Path(rel_path)
    if path.is_absolute():
        return str(path)
    if path.parts and path.parts[0] == settings.DATA_DIR.name:
        path = Path(*path.parts[1:])
    return str((settings.DATA_DIR / path).resolve())


def _encode(query: str | Path, modality: QueryModality) -> np.ndarray:
    if modality == "text":
        return _ENCODER.encode_text(str(query))
    if modality == "image":
        return _ENCODER.encode_image(query)
    return _ENCODER.encode_video(query)


def _search_milvus(query_vector: np.ndarray, top_k: int) -> list[dict]:
    client = _get_client()
    if client is None:
        return []

    try:
        results = client.search(
            collection_name=settings.COLLECTION_NAME,
            data=[query_vector.tolist()],
            limit=top_k,
            anns_field="video_vector",
            search_params={"metric_type": "COSINE"},
            timeout=5,
            output_fields=["video_path"],
        )
    except Exception:
        return []

    rows = []
    for hit in results[0] if results else []:
        if isinstance(hit, dict):
            score = float(hit.get("distance", hit.get("score", 0.0)))
            entity = hit.get("entity") or {}
            video_path = entity.get("video_path") if isinstance(entity, dict) else ""
        else:
            score = float(getattr(hit, "distance", getattr(hit, "score", 0.0)))
            entity = getattr(hit, "entity", {})
            video_path = entity.get("video_path") if isinstance(entity, dict) else getattr(entity, "video_path", "")
        record = _META_BY_VIDEO.get(str(Path(video_path)).lstrip("./"), {})
        rows.append(
            {
                "id": int(record.get("id", 0)) if record else 0,
                "name": record.get("name", ""),
                "title": record.get("title", ""),
                "score": score,
                "video_path": _resolve_path(video_path or ""),
            }
        )
    return rows


def _get_client() -> MilvusClient | None:
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    if not (settings.ZILLIZ_URI and settings.ZILLIZ_TOKEN):
        return None
    try:
        from pymilvus import MilvusClient

        _CLIENT = MilvusClient(uri=settings.ZILLIZ_URI, token=settings.ZILLIZ_TOKEN, timeout=5)
    except Exception:
        _CLIENT = None
    return _CLIENT


def _search_local(query: str | Path, modality: QueryModality, top_k: int) -> list[dict]:
    query_text = str(query).strip().lower()
    if not query_text:
        return []

    results = []
    for record in load_meta():
        haystack = " ".join(
            str(record.get(field, ""))
            for field in ("name", "title", "name_en", "tags", "video_file", "image_file")
        ).lower()
        score = 0.0
        if query_text in haystack:
            score += 10.0
        for token in query_text.split():
            if token and token in haystack:
                score += 1.0
        if score > 0:
            results.append(
                {
                    "id": int(record.get("id", 0)),
                    "name": record.get("name", ""),
                    "title": record.get("title", ""),
                    "score": score,
                    "video_path": _resolve_path(record["video_file"]),
                }
            )
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]


def search(query: str | Path | None, modality: QueryModality, top_k: int = settings.TOP_K) -> list[dict]:
    if query is None or str(query).strip() == "":
        return []

    query_vector = _encode(query, modality)
    results = _search_milvus(query_vector, top_k)
    if results:
        return results
    return _search_local(query, modality, top_k)
