from castle.enums import SupportedConceptModel
from castle.models.base import ConceptModel
from castle.models.pcbm import PostHocConceptBottleneckModel


MODEL_REGISTRY: dict[SupportedConceptModel, type[ConceptModel]] = {
    SupportedConceptModel.PCBM: PostHocConceptBottleneckModel,
}
