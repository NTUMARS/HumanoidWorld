"""Registers a modality config for GR00T's NEW_EMBODIMENT tag: one image per camera and one state (the current frame),
16 future actions, all values absolute."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

from training.groot.layout import ACTION, CAMERAS, HORIZON, STATE


def register(robot, action_dim):
    absolute = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
    register_modality_config({
        'video': ModalityConfig(delta_indices=[0], modality_keys=list(CAMERAS[robot])),
        'state': ModalityConfig(delta_indices=[0], modality_keys=list(STATE[robot])),
        'action': ModalityConfig(delta_indices=list(range(HORIZON)), modality_keys=list(ACTION[action_dim]),
                                 action_configs=[absolute] * len(ACTION[action_dim])),
        'language': ModalityConfig(delta_indices=[0], modality_keys=['annotation.human.task_description']),
    }, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
