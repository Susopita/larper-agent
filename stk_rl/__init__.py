"""Utilidades de RL para STK Agent (Ray RLlib + PySuperTuxKart2)."""

from .checkpoints import is_rllib_checkpoint, iter_checkpoints, latest_checkpoint
from .env import (
    ENV_NAME,
    MODEL_CONFIG,
    N_VEC,
    N_VEC_LOOKBACK,
    DEFAULT_ENV_CONFIG,
    STKRLlibEnv,
    action_to_stk,
    decode_action,
    register_env,
    resize_frame,
)

__all__ = [
    "ENV_NAME",
    "MODEL_CONFIG",
    "N_VEC",
    "N_VEC_LOOKBACK",
    "DEFAULT_ENV_CONFIG",
    "STKRLlibEnv",
    "action_to_stk",
    "decode_action",
    "is_rllib_checkpoint",
    "iter_checkpoints",
    "latest_checkpoint",
    "register_env",
    "resize_frame",
    "MODEL_NAME",
    "AGENT_NAME",
]

# Nombres públicos del proyecto.
MODEL_NAME = "LarpNet"
AGENT_NAME = "larper"
