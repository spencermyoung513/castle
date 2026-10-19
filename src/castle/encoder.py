from __future__ import annotations

from typing import Any, Literal

import open_clip
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

SupportedEncoder = Literal[
    "openai/clip-vit-base-patch32",
    "openai/clip-rn50",
    "google/siglip2-base-patch16-224",
]

SUPPORTED_ENCODERS: dict[str, dict[str, Any]] = {
    "openai/clip-vit-base-patch32": {
        "backend": "transformers",
        "family": "clip",
        "text_kwargs": {"padding": True},
    },
    # OpenAI CLIP ResNet-50 used by Post-hoc CBMs (`clip.load("RN50")`).
    # Loaded via open_clip with the quick-gelu config to match the original.
    "openai/clip-rn50": {
        "backend": "open_clip",
        "family": "clip",
        "open_clip_model": "RN50-quickgelu",
        "open_clip_pretrained": "openai",
    },
    "google/siglip2-base-patch16-224": {
        "backend": "transformers",
        "family": "siglip",
        "text_kwargs": {"padding": "max_length", "truncation": True},
    },
}


class VLMEncoder:
    """Encodes images and text into the same latent space."""

    def __init__(
        self,
        model_name: SupportedEncoder | str = "google/siglip2-base-patch16-224",
        device: str = "cpu",
    ):
        """Initialize a `VLMEncoder`.

        Args:
            model_name: Identifier for the model. Must be one of the allowlisted
                encoders. Defaults to "google/siglip2-base-patch16-224".
            device: Accelerator to use for the model. Defaults to "cpu".
        """
        if model_name not in SUPPORTED_ENCODERS:
            supported = ", ".join(sorted(SUPPORTED_ENCODERS))
            raise ValueError(
                f"Unsupported encoder {model_name!r}. Supported: {supported}"
            )

        self.model_name = model_name
        self.spec = SUPPORTED_ENCODERS[model_name]
        self.backend = self.spec["backend"]
        self.device = torch.device(device)

        if self.backend == "transformers":
            self._init_transformers()
        elif self.backend == "open_clip":
            self._init_open_clip()
        else:
            raise ValueError(f"Unknown encoder backend {self.backend!r}")

    def _init_transformers(self) -> None:
        self.text_kwargs = self.spec["text_kwargs"]
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        cfg = self.model.config
        self.embed_dim = (
            getattr(cfg, "projection_dim", None) or cfg.vision_config.hidden_size
        )

    def _init_open_clip(self) -> None:
        model_id = self.spec["open_clip_model"]
        pretrained = self.spec["open_clip_pretrained"]
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_id, pretrained=pretrained
        )
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_id)
        self.embed_dim = int(self.model.visual.output_dim)

    @torch.inference_mode()
    def encode_images(
        self, images: list[Image.Image], normalize: bool = True
    ) -> torch.Tensor:
        if self.backend == "open_clip":
            pixel_values = torch.stack([self.preprocess(img) for img in images])
            embeddings = self.model.encode_image(pixel_values.to(self.device))
            embeddings = embeddings.float()
        else:
            inp: dict[str, torch.Tensor] = self.processor(
                images=images, return_tensors="pt"
            )
            inp = {k: v.to(self.device) for k, v in inp.items()}
            embeddings = self.model.get_image_features(**inp).pooler_output

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], normalize: bool = True) -> torch.Tensor:
        if self.backend == "open_clip":
            tokens = self.tokenizer(texts).to(self.device)
            embeddings = self.model.encode_text(tokens).float()
        else:
            inp: dict[str, torch.Tensor] = self.processor(
                text=texts, return_tensors="pt", **self.text_kwargs
            )
            inp = {k: v.to(self.device) for k, v in inp.items()}
            embeddings = self.model.get_text_features(**inp).pooler_output

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings
