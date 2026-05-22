from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from config import settings
import torch

_DEFAULT_INSTRUCTION = (
    "Represent the input for cross-modal retrieval against the cooking-video corpus."
)


class Encoder:
    dim = 2048

    def __init__(self) -> None:
        self._model = None
        self._processor = None

    def encode_text(self, text: str) -> np.ndarray:
        text = text.strip()
        if not text:
            raise ValueError("text is empty")
        return self._encode({"text": text})

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(path)
        return self._encode({"image": str(path)})

    def encode_video(self, video_path: str | Path) -> np.ndarray:
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(path)
        return self._encode({"video": str(path)})

    def _load_runtime(self) -> tuple[Any, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor

        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        self._model = Qwen3VLModel.from_pretrained(
            str(settings.MODEL_PATH),
            trust_remote_code=True,
        )
        self._processor = Qwen3VLProcessor.from_pretrained(
            str(settings.MODEL_PATH),
            padding_side="right",
        )
        self._model.eval()
        return self._model, self._processor

    def _build_conversation(self, payload: dict[str, str]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        if "image" in payload:
            content.append(
                {
                    "type": "image",
                    "image": payload["image"],
                    "min_pixels": 65536,
                    "max_pixels": 786432,
                }
            )
        if "video" in payload:
            content.append(
                {
                    "type": "video",
                    "video": payload["video"],
                    "fps": 1.0,
                    "num_frames": 8,
                }
            )
        if "text" in payload:
            content.append({"type": "text", "text": payload["text"]})
        return [
            {"role": "system", "content": [{"type": "text", "text": _DEFAULT_INSTRUCTION}]},
            {"role": "user", "content": content or [{"type": "text", "text": "NULL"}]},
        ]

    @staticmethod
    def _pool_last_hidden(hidden_state, attention_mask):
        import torch

        flipped_tensor = attention_mask.flip(dims=[1])
        last_one_positions = flipped_tensor.argmax(dim=1)
        col = attention_mask.shape[1] - last_one_positions - 1
        row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
        return hidden_state[row, col]

    def _encode(self, payload: dict[str, str]) -> np.ndarray:
        model, processor = self._load_runtime()
        conversations = [self._build_conversation(payload)]
        text = processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)

        images = None
        videos = None
        video_metadata = None
        if "image" in payload:
            with Image.open(payload["image"]) as image:
                images = [image.convert("RGB")]
        elif "video" in payload:
            videos, video_metadata = self._load_video(payload["video"])

        inputs = processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            truncation=True,
            max_length=2048,
            padding=True,
            return_tensors="pt",
            fps=None,
            num_frames=8,
            min_pixels=65536,
            max_pixels=786432,
        )

        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        outputs = model(**inputs)
        hidden_state = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        embeddings = self._pool_last_hidden(hidden_state, attention_mask)
        embeddings = embeddings.to(torch.float32).detach().numpy()

        # tensor.detach().numpy()
        
        if embeddings.ndim == 2:
            embeddings = embeddings[0]
        norm = float(np.linalg.norm(embeddings))
        if norm:
            embeddings = embeddings / norm
        if embeddings.shape != (self.dim,):
            raise ValueError(f"unexpected embedding shape: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def _load_video(self, video_path: str) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(video_path)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: list[np.ndarray] = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        cap.release()

        if not frames:
            raise ValueError(f"video contains no frames: {video_path}")

        if total_num_frames <= 0:
            total_num_frames = len(frames)
        if fps <= 0:
            fps = 1.0

        video = np.stack(frames, axis=0).astype(np.uint8)
        return [video], [{"fps": fps, "total_num_frames": total_num_frames}]
