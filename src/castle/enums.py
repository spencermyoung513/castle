from enum import Enum


class SupportedDataset(Enum):
    CIFAR_10 = "cifar-10"
    CIFAR_100 = "cifar-100"
    CUB_200_2011 = "cub-200-2011"
    FOOD_101 = "food-101"


class SupportedEncoder(Enum):
    CLIP_VIT_BASE_PATCH32 = "openai/clip-vit-base-patch32"
    CLIP_RN50 = "openai/clip-rn50"
    SIGLIP2_BASE_PATCH16_224 = "google/siglip2-base-patch16-224"


class SupportedConceptModel(Enum):
    LINEAR = "linear"
    PCBM = "pcbm"
    PCBM_H = "pcbm-h"
    CREG = "creg"
