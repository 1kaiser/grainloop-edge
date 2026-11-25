"""Flax NNX granulometry model architectures."""

from .common import (
    GSD_CM_PER_PX,
    MESH_COORDS_125X050,
    MESH_H,
    MESH_W,
    NUM_MESH_NODES,
    PHYSICAL_HEIGHT_M,
    PHYSICAL_WIDTH_M,
    RMSNorm,
    jax_sieve_softmax,
    zscore_normalize,
)
from .baselines import (
    ConvNeXt_Nano_Grain,
    FCN_GRAINet,
    GraphGPS_ViG_Grain,
    MeshGraphormer_Grain,
    MobileNetV3_ASPP_Grain,
    ViTTiny_STRING2D_Cayley,
    build_model,
    count_params,
)
from .loop_grain_vit import LoopGrainViT

MODEL_REGISTRY = {
    "loop_grain_vit": LoopGrainViT,
    "mesh_graphormer": MeshGraphormer_Grain,
    "graphgps_vig": GraphGPS_ViG_Grain,
    "convnext_nano": ConvNeXt_Nano_Grain,
    "mobilenetv3_aspp": MobileNetV3_ASPP_Grain,
    "fcn_resnet": FCN_GRAINet,
    "vit_cayley": ViTTiny_STRING2D_Cayley,
}

__all__ = [
    "MODEL_REGISTRY",
    "LoopGrainViT",
    "MeshGraphormer_Grain",
    "GraphGPS_ViG_Grain",
    "ConvNeXt_Nano_Grain",
    "MobileNetV3_ASPP_Grain",
    "FCN_GRAINet",
    "ViTTiny_STRING2D_Cayley",
    "build_model",
    "count_params",
    "RMSNorm",
    "MESH_COORDS_125X050",
    "MESH_H",
    "MESH_W",
    "NUM_MESH_NODES",
    "PHYSICAL_HEIGHT_M",
    "PHYSICAL_WIDTH_M",
    "GSD_CM_PER_PX",
    "jax_sieve_softmax",
    "zscore_normalize",
]
