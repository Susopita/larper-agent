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
            self._freeze_encoder()

    # ------------------------------------------------------------ obs uint8
    # El entorno puede emitir observaciones uint8 (``obs_uint8``) para mover
    # 4x menos datos entre EnvRunners y learners por la red del clúster. La
    # red se preentrenó con floats en [0, 1], así que se normaliza aquí.
    @staticmethod
    def _normalize(batch):
        obs = batch.get("obs") if isinstance(batch, dict) else None
        if isinstance(obs, torch.Tensor) and obs.dtype == torch.uint8:
            batch = dict(batch)
            batch["obs"] = obs.float().div_(255.0)
        return batch

    def _forward(self, batch, **kwargs):
        return super()._forward(self._normalize(batch), **kwargs)

    def _forward_train(self, batch, **kwargs):
        return super()._forward_train(self._normalize(batch), **kwargs)

    def compute_values(self, batch, embeddings=None):
        return super().compute_values(self._normalize(batch), embeddings)

    def _freeze_encoder(self) -> None:
        encoder = getattr(self, "encoder", None)
        if encoder is not None:
            for param in encoder.parameters():
                param.requires_grad_(False)
            print("[LarpNet] encoder congelado")


# Alias de compatibilidad: checkpoints antiguos guardaron la clase con este
# nombre. No cambia el comportamiento; permite seguir restaurándolos.
STKPPOModule = LarpNet
