# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Register Studio's SO-101 with the pinned NVIDIA launcher's native config API."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig
from gr00t_so101 import GROUPS, LANGUAGE, ROLES

register_modality_config(
    {
        "video": ModalityConfig(delta_indices=[0], modality_keys=list(ROLES)),
        "state": ModalityConfig(delta_indices=[0], modality_keys=list(GROUPS)),
        "action": ModalityConfig(
            delta_indices=list(range(16)),
            modality_keys=list(GROUPS),
            action_configs=[
                ActionConfig(rep=rep, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
                for rep in (ActionRepresentation.RELATIVE, ActionRepresentation.ABSOLUTE)
            ],
        ),
        "language": ModalityConfig(delta_indices=[0], modality_keys=[f"annotation.{LANGUAGE}"]),
    },
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
