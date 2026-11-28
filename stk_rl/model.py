"""LarpNet: modelo PPO explícito para STK Agent.

RLlib construye la red por defecto (CNN + cabezas pi/vf) a partir de
``MODEL_CONFIG``. Esta subclase existe para poder:

* cargar un *state dict* preentrenado (MARWIL/AWR) al empezar un run;
* congelar el encoder si se quiere hacer fine-tuning solo de las cabezas;
* dejar un punto único y versionable donde añadir una arquitectura propia
  más adelante (sobrescribiendo ``setup`` o ``_forward_*``).
"""

from __future__ import annotations

from pathlib import Path

import torch
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import (
    DefaultPPOTorchRLModule,
)


MODEL_NAME = "LarpNet"


class LarpNet(DefaultPPOTorchRLModule):
    """Modelo LarpNet: PPO default de RLlib + pesos preentrenados opcionales."""

    def setup(self) -> None:
        super().setup()

        cfg = self.model_config or {}
        pretrained = cfg.get("pretrained_state")
        if pretrained:
            path = Path(str(pretrained)).expanduser()
            if path.is_file():
                state = torch.load(path, map_location="cpu", weights_only=False)
                self.set_state(state)
                print(f"[LarpNet] pesos preentrenados cargados desde {path}")
            else:
                print(f"[LarpNet][aviso] no existe {path}; se usan pesos aleatorios")

        if bool(cfg.get("freeze_encoder", False)):
            encoder = getattr(self, "encoder", None)
            if encoder is not None:
                for param in encoder.parameters():
                    param.requires_grad_(False)
                print("[LarpNet] encoder congelado")


# Alias de compatibilidad: checkpoints antiguos guardaron la clase con este
# nombre. No cambia el comportamiento; permite seguir restaurándolos.
STKPPOModule = LarpNet
