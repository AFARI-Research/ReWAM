from __future__ import annotations

import math
from typing import Any, Dict, Iterable

import torch
from torch.optim import Optimizer

from .optim_utils import _as_tuple, zeropower_via_newtonschulz5


DEFAULT_MUON_PARAM_PATTERNS = (
    "attn.q.weight",
    "attn.k.weight",
    "attn.v.weight",
    "attn.o.weight",
    "mlp.w1.weight",
    "mlp.w2.weight",
    "mlp.w3.weight",
)


class HybridMuon(Optimizer):
    """Muon for Transformer matrices with an AdamW fallback group."""

    def __init__(
        self,
        muon_params: Iterable[torch.nn.Parameter],
        adamw_params: Iterable[torch.nn.Parameter],
        muon_lr: float,
        adamw_lr: float,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        muon_weight_decay: float = 0.0,
        adamw_weight_decay: float = 0.0,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        if not muon_params:
            raise ValueError("HybridMuon requires at least one Muon parameter.")
        if not adamw_params:
            raise ValueError("HybridMuon requires at least one AdamW parameter.")
        if {id(p) for p in muon_params} & {id(p) for p in adamw_params}:
            raise ValueError("Muon and AdamW parameter groups must be disjoint.")
        for p in muon_params:
            if p.ndim != 2:
                raise ValueError(f"Muon parameters must be 2D, got shape {tuple(p.shape)}")

        param_groups = [
            {
                "params": muon_params,
                "name": "muon",
                "algorithm": "muon",
                "lr": float(muon_lr),
                "weight_decay": float(muon_weight_decay),
                "momentum": float(momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
            },
            {
                "params": adamw_params,
                "name": "adamw",
                "algorithm": "adamw",
                "lr": float(adamw_lr),
                "weight_decay": float(adamw_weight_decay),
                "betas": tuple(float(v) for v in adamw_betas),
                "eps": float(adamw_eps),
            },
        ]
        super().__init__(param_groups, defaults={})

    @staticmethod
    def _adjust_muon_lr(lr: float, shape: torch.Size) -> float:
        return lr * 0.2 * math.sqrt(max(shape[0], shape[1]))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["algorithm"] == "muon":
                self._step_muon(group)
            elif group["algorithm"] == "adamw":
                self._step_adamw(group)
            else:
                raise ValueError(f"Unknown optimizer algorithm: {group['algorithm']}")
        return loss

    def _step_muon(self, group: Dict[str, Any]) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]

        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("HybridMuon does not support sparse gradients.")

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buffer = state["momentum_buffer"]
            buffer.mul_(momentum).add_(grad)
            update = grad.add(buffer, alpha=momentum) if group["nesterov"] else buffer
            compute_dtype = torch.bfloat16 if update.device.type == "cuda" else torch.float32
            update = zeropower_via_newtonschulz5(
                update.to(dtype=compute_dtype), steps=group["ns_steps"],
            )

            if weight_decay != 0:
                p.mul_(1 - lr * weight_decay)
            adjusted_lr = self._adjust_muon_lr(lr, p.shape)
            p.add_(update.to(dtype=p.dtype), alpha=-adjusted_lr)

    def _step_adamw(self, group: Dict[str, Any]) -> None:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]

        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("HybridMuon AdamW does not support sparse gradients.")

            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["moment1"] = torch.zeros_like(grad)
                state["moment2"] = torch.zeros_like(grad)
            state["step"] += 1
            step = state["step"]
            moment1 = state["moment1"]
            moment2 = state["moment2"]
            moment1.lerp_(grad, 1 - beta1)
            moment2.lerp_(grad.square(), 1 - beta2)

            if weight_decay != 0:
                p.mul_(1 - lr * weight_decay)
            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            step_size = lr * math.sqrt(bias_correction2) / bias_correction1
            p.addcdiv_(moment1, moment2.sqrt().add_(eps), value=-step_size)


def build_hybrid_muon_optimizer(model, training_cfg):
    opt_cfg: Dict[str, Any] = dict(training_cfg.get("optimizer", {}))
    base_lr = float(opt_cfg.get("lr", training_cfg.get("base_lr", 2e-4)))
    muon_lr = float(opt_cfg.get("muon_lr", base_lr))
    adamw_lr = float(opt_cfg.get("adamw_lr", base_lr))
    shared_weight_decay = float(opt_cfg.get("weight_decay", opt_cfg.get("wd", 0.0)))
    muon_weight_decay = float(opt_cfg.get("muon_weight_decay", shared_weight_decay))
    adamw_weight_decay = float(opt_cfg.get("adamw_weight_decay", shared_weight_decay))
    adamw_betas = _as_tuple(opt_cfg.get("betas", opt_cfg.get("beta", (0.9, 0.95))))
    adamw_eps = float(opt_cfg.get("eps", 1e-8))
    momentum = float(opt_cfg.get("momentum", 0.95))
    nesterov = bool(opt_cfg.get("nesterov", True))
    ns_steps = int(opt_cfg.get("ns_steps", 5))
    patterns = tuple(opt_cfg.get("muon_param_patterns", DEFAULT_MUON_PARAM_PATTERNS))

    muon_params = []
    adamw_params = []
    frozen_numel = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            frozen_numel += p.numel()
            continue
        if p.ndim == 2 and any(pattern in name for pattern in patterns):
            muon_params.append(p)
        else:
            adamw_params.append(p)

    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if muon_ids & adamw_ids:
        raise RuntimeError("Muon and AdamW parameter groups overlap.")
    if muon_ids | adamw_ids != trainable_ids:
        raise RuntimeError("HybridMuon parameter grouping missed trainable parameters.")

    optimizer = HybridMuon(
        muon_params=muon_params,
        adamw_params=adamw_params,
        muon_lr=muon_lr,
        adamw_lr=adamw_lr,
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        muon_weight_decay=muon_weight_decay,
        adamw_weight_decay=adamw_weight_decay,
        adamw_betas=adamw_betas,
        adamw_eps=adamw_eps,
    )
    muon_numel = sum(p.numel() for p in muon_params)
    adamw_numel = sum(p.numel() for p in adamw_params)
    optim_msg = (
        f"Optimizer: HybridMuon; Muon={len(muon_params)} tensors/{muon_numel:,} params "
        f"(lr={muon_lr}), AdamW={len(adamw_params)} tensors/{adamw_numel:,} params "
        f"(lr={adamw_lr}), frozen excluded={frozen_numel:,} params"
    )
    return optimizer, optim_msg
