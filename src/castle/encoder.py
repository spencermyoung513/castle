from __future__ import annotations

from typing import Any, Literal

from transformers import AutoModel, AutoProcessor
from PIL import Image
import torch

SupportedEncoder = Literal[
    "openai/clip-vit-base-patch32",
    "google/siglip2-base-patch16-224",
]

SUPPORTED_ENCODERS: dict[str, dict[str, Any]] = {
    "openai/clip-vit-base-patch32": {
        "family": "clip",
        "text_kwargs": {"padding": True},
    },
    "google/siglip2-base-patch16-224": {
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
            model_name: HuggingFace identifier for the model. Must be one of
                the allowlisted encoders. Defaults to "google/siglip2-base-patch16-224".
            device: Accelerator to use for the model. Defaults to "cpu".
        """
        if model_name not in SUPPORTED_ENCODERS:
            supported = ", ".join(sorted(SUPPORTED_ENCODERS))
            raise ValueError(
                f"Unsupported encoder {model_name!r}. Supported: {supported}"
            )

        self.model_name = model_name
        self.text_kwargs = SUPPORTED_ENCODERS[model_name]["text_kwargs"]
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        cfg = self.model.config
        self.embed_dim = (
            getattr(cfg, "projection_dim", None) or cfg.vision_config.hidden_size
        )

    @torch.inference_mode()
    def encode_images(
        self, images: list[Image.Image], normalize: bool = True
    ) -> torch.Tensor:
        inp: dict[str, torch.Tensor] = self.processor(
            images=images, return_tensors="pt"
        )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        embeddings: torch.Tensor = self.model.get_image_features(**inp).pooler_output

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], normalize: bool = True) -> torch.Tensor:
        inp: dict[str, torch.Tensor] = self.processor(
            text=texts, return_tensors="pt", **self.text_kwargs
        )
        inp = {k: v.to(self.device) for k, v in inp.items()}
        embeddings: torch.Tensor = self.model.get_text_features(**inp).pooler_output

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings
