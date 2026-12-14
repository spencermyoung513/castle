from pathlib import Path

from castle.enums import SupportedConceptModel
from castle.models.base import ConceptModel
from castle.models.creg import ConceptRegularizedModel
from castle.models.linear import LinearModel
from castle.models.pcbm import (
    PostHocConceptBottleneckModel,
    HybridPostHocConceptBottleneckModel,
)


MODEL_REGISTRY: dict[SupportedConceptModel, type[ConceptModel]] = {
    SupportedConceptModel.LINEAR: LinearModel,
    SupportedConceptModel.PCBM: PostHocConceptBottleneckModel,
    SupportedConceptModel.PCBM_H: HybridPostHocConceptBottleneckModel,
    SupportedConceptModel.CREG: ConceptRegularizedModel,
}


def save_model(model: ConceptModel, path: Path) -> None:
    for name, model_class in MODEL_REGISTRY.items():
        if type(model) is model_class:
            model.save(path)
            path.with_suffix(path.suffix + ".type").write_text(
                name.value + "\n", encoding="utf-8"
            )
            return
    raise ValueError(f"Unregistered concept model: {type(model).__name__}")


def load_model(path: Path, *, device: str = "cpu") -> ConceptModel:
    model_type_path = path.with_suffix(path.suffix + ".type")
    name = SupportedConceptModel(model_type_path.read_text(encoding="utf-8").strip())
    return MODEL_REGISTRY[name].load(path, device=device)
