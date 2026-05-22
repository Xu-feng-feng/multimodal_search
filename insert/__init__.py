from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from config import settings
from dataset import get_video_path, load_meta

COLLECTION_NAME = settings.COLLECTION_NAME
EMBEDDING_SCHEMA = "zilliz_min_video"
EMBEDDING_DIM = 2048
VIDEO_PATH_MAX_LENGTH = 500


def _get_client():
    if not settings.ZILLIZ_URI or not settings.ZILLIZ_TOKEN:
        raise ValueError("ZILLIZ_URI / ZILLIZ_TOKEN is not configured")

    from pymilvus import MilvusClient

    return MilvusClient(uri=settings.ZILLIZ_URI, token=settings.ZILLIZ_TOKEN, timeout=10)


def _build_schema():
    from pymilvus import MilvusClient
    from pymilvus.client.types import DataType

    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True)
    schema.add_field(
        field_name="video_vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=EMBEDDING_DIM,
    )
    schema.add_field(
        field_name="video_path",
        datatype=DataType.VARCHAR,
        max_length=VIDEO_PATH_MAX_LENGTH,
    )
    return schema


def _build_index_params():
    from pymilvus import MilvusClient

    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="video_vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
        index_name="video_vector_index",
    )
    return index_params


def create_collection(delete_exist: bool = False) -> None:
    client = _get_client()
    if client.has_collection(collection_name=COLLECTION_NAME):
        if not delete_exist:
            print(f"集合 {COLLECTION_NAME} 已存在,跳过创建")
            return
        client.drop_collection(collection_name=COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        schema=_build_schema(),
        index_params=_build_index_params(),
    )


def _normalize_vector(vector: np.ndarray) -> list[float]:
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (EMBEDDING_DIM,):
        raise ValueError(f"unexpected embedding shape: {array.shape}")
    return array.tolist()


def _load_npy_payload(npy_path: str | Path) -> dict[str, Any]:
    path = Path(npy_path)
    if not path.exists():
        raise FileNotFoundError(path)

    payload = np.load(path, allow_pickle=True)
    if isinstance(payload, np.ndarray) and payload.shape == ():
        payload = payload.item()
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected npy payload type: {type(payload)!r}")

    version = payload.get("version")
    if version is not None and int(version) < 2:
        raise ValueError(f"unsupported npy version: {version}")

    schema = payload.get("schema")
    if schema is not None and schema != EMBEDDING_SCHEMA:
        raise ValueError(f"unsupported npy schema: {schema!r}")

    if "video_path" not in payload and "video_file" not in payload:
        raise ValueError("missing video_path/video_file in npy payload")
    if "video_vector" not in payload and "embedding_video" not in payload:
        raise ValueError("missing video_vector/embedding_video in npy payload")
    return payload


def _rows_from_npy(npy_path: str | Path) -> list[dict[str, Any]]:
    payload = _load_npy_payload(npy_path)
    video_files = np.asarray(payload.get("video_path", payload.get("video_file")), dtype=object)
    embeddings = np.asarray(payload.get("video_vector", payload.get("embedding_video")), dtype=np.float32)

    if video_files.shape[0] != embeddings.shape[0]:
        raise ValueError("video_file and embedding_video length mismatch")

    rows: list[dict[str, Any]] = []
    for video_file, embedding in zip(video_files, embeddings, strict=True):
        rows.append(
            {
                "video_path": str(video_file),
                "video_vector": _normalize_vector(embedding),
            }
        )
    return rows


def _rows_from_encode() -> list[dict[str, Any]]:
    from encoder import Encoder

    encoder = Encoder()
    rows: list[dict[str, Any]] = []
    for record in load_meta():
        item_id = int(record["id"])
        video_path = str(record["video_file"])
        rows.append(
            {
                "video_path": video_path,
                "video_vector": _normalize_vector(encoder.encode_video(get_video_path(item_id))),
            }
        )
    return rows


def _insert_rows(rows: Iterable[dict[str, Any]], delete_exist: bool = False) -> int:
    rows = list(rows)
    if not rows:
        return 0

    create_collection(delete_exist=delete_exist)
    client = _get_client()
    result = client.insert(collection_name=COLLECTION_NAME, data=rows)
    client.flush(collection_name=COLLECTION_NAME)
    return int(result.get("insert_count", len(rows)))


def insert_from_npy(npy_path: str | Path, delete_exist: bool = False) -> int:
    return _insert_rows(_rows_from_npy(npy_path), delete_exist=delete_exist)


def insert_from_encode(delete_exist: bool = False) -> int:
    return _insert_rows(_rows_from_encode(), delete_exist=delete_exist)


def insert(mode: str = "npy", npy_path: str | Path | None = None, delete_exist: bool = False) -> int:
    if mode == "npy":
        path = Path(npy_path) if npy_path is not None else settings.DATA_DIR / "dish_embeddings.npy"
        return insert_from_npy(path, delete_exist=delete_exist)
    if mode == "encode":
        return insert_from_encode(delete_exist=delete_exist)
    raise ValueError(f"unsupported mode: {mode}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create Milvus collection and insert video embeddings.")
    parser.add_argument(
        "--mode",
        choices=["npy", "encode"],
        default="npy",
        help="npy mode loads DATA_DIR/dish_embeddings.npy by default; encode mode computes embeddings locally",
    )
    parser.add_argument("--npy", type=Path, default=None, help="Path to dish_embeddings.npy")
    parser.add_argument(
        "--delete-exist",
        action="store_true",
        help="Drop existing collection before recreating it",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    count = insert(mode=args.mode, npy_path=args.npy, delete_exist=args.delete_exist)
    print(f"插入完成: {count} 条")
    return 0
