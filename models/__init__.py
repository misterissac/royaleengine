"""RoyaleEngine models package."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from torch import nn

from .dilated_resnet_gru import DilatedResNetGRU, DilatedResNetGRUConfig
from .entity_spatial_z2 import EntitySpatialZ2Config, EntitySpatialZ2Net


def build_model_from_config(
    card_stats_matrix: np.ndarray,
    model_config: Mapping[str, Any] | DilatedResNetGRUConfig | EntitySpatialZ2Config,
    state_dict: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Instantiate `DilatedResNetGRU` or `EntitySpatialZ2Net` from a config object or dict."""
    if isinstance(model_config, EntitySpatialZ2Config):
        return EntitySpatialZ2Net(card_stats_matrix, model_config)
    if isinstance(model_config, DilatedResNetGRUConfig):
        return DilatedResNetGRU(card_stats_matrix, model_config)

    arch = str(model_config.get("arch", "dilated_resnet_gru")).strip().lower()
    if arch == "entity_spatial_z2" or bool(model_config.get("use_v32_obs", False)):
        cfg_v32 = EntitySpatialZ2Config.from_checkpoint(model_config, state_dict)
        return EntitySpatialZ2Net(card_stats_matrix, cfg_v32)
    cfg_v30 = DilatedResNetGRUConfig.from_checkpoint(dict(model_config), state_dict)
    return DilatedResNetGRU(card_stats_matrix, cfg_v30)


__all__ = [
    "DilatedResNetGRU",
    "DilatedResNetGRUConfig",
    "EntitySpatialZ2Config",
    "EntitySpatialZ2Net",
    "build_model_from_config",
]
