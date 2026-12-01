"""Learner PPO con ancla de imitación hacia la política preentrenada (AWR/BC).

El PPO puro desde AWR53 "olvida" manejar en pocas iteraciones: la recompensa
es ruidosa con 20 karts y el gradiente empuja la política lejos de lo que
aprendió de los humanos. Este learner añade a la pérdida de PPO

    bc_kl_coeff * KL(pi_ref || pi)

donde ``pi_ref`` es una copia congelada de la red tal como quedó tras cargar
``pretrained_state`` (es decir, la política de imitación). Así PPO solo puede
mejorar *alrededor* de lo que ya sabe hacer.

Se activa con ``config.learners(learner_class=AnchoredPPOLearner)`` y
``config.training(learner_config_dict={"bc_kl_coeff": 0.1})``.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn.functional as F
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.columns import Columns


class AnchoredPPOLearner(PPOTorchLearner):
    """PPOTorchLearner + KL hacia una copia congelada de la red inicial."""

    def build(self) -> None:
        super().build()
        cfg = getattr(self.config, "learner_config_dict", None) or {}
        self._bc_kl_coeff = float(cfg.get("bc_kl_coeff", 0.0))
        self._ref_modules: dict[str, torch.nn.Module] = {}
        if self._bc_kl_coeff <= 0.0:
            return
        for module_id in self.module.keys():
            module = self.module[module_id].unwrapped()
            ref = copy.deepcopy(module)
            ref.eval()
            for param in ref.parameters():
                param.requires_grad_(False)
            self._ref_modules[module_id] = ref
        print(f"[anchor] KL hacia la política inicial, coef={self._bc_kl_coeff}", flush=True)

    @staticmethod
    def _multicategorical_kl(ref_logits, logits, nvec) -> torch.Tensor:
        """KL(ref || pi) sumada sobre las dimensiones de MultiDiscrete."""
        total = torch.zeros(logits.shape[0], device=logits.device)
        start = 0
        for size in nvec:
            end = start + int(size)
            ref_logp = F.log_softmax(ref_logits[:, start:end], dim=-1)
            logp = F.log_softmax(logits[:, start:end], dim=-1)
            total = total + torch.sum(ref_logp.exp() * (ref_logp - logp), dim=-1)
            start = end
        return total

    def compute_loss_for_module(
        self,
        *,
        module_id: str,
        config: Any,
        batch: dict[str, Any],
        fwd_out: dict[str, Any],
    ):
        loss = super().compute_loss_for_module(
            module_id=module_id, config=config, batch=batch, fwd_out=fwd_out
        )
        ref = self._ref_modules.get(module_id)
        if ref is None:
            return loss

        with torch.no_grad():
            ref_out = ref.forward_train(batch)
        logits = fwd_out[Columns.ACTION_DIST_INPUTS]
        ref_logits = ref_out[Columns.ACTION_DIST_INPUTS]
        nvec = self.module[module_id].unwrapped().action_space.nvec
        kl = self._multicategorical_kl(ref_logits, logits, nvec)
        if Columns.LOSS_MASK in batch:
            mask = batch[Columns.LOSS_MASK]
            kl_mean = torch.sum(kl[mask]) / torch.clamp(torch.sum(mask), min=1)
        else:
            kl_mean = torch.mean(kl)

        self.metrics.log_value((module_id, "bc_kl"), kl_mean.detach(), window=1)
        return loss + self._bc_kl_coeff * kl_mean
