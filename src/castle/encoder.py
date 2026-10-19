from transformers import AutoModel, AutoProcessor
from PIL import Image
import torch


class VLMEncoder:
    """Encodes images and text into the same latent space."""

    def __init__(
        self, model_name: str = "google/siglip2-base-patch16-224", device: str = "cpu"
    ):
        """Initialize a `VLMEncoder`.

        Args:
            model_name: HuggingFace identifier for the model. Defaults to "google/siglip2-base-patch16-224".
            device: Accelerator to use for the model. Defaults to "cpu".
        """
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.embed_dim = self.model.config.hidden_size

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
        inp: dict[str, torch.Tensor] = self.processor(text=texts, return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        embeddings: torch.Tensor = self.model.get_text_features(**inp).pooler_output

        if normalize:
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        return embeddings
