from __future__ import annotations

import torch
import torch.nn.functional as F


def _as_total(mask: torch.Tensor, denominator: torch.Tensor | float | None) -> torch.Tensor:
    if denominator is None:
        return mask.sum()
    return torch.as_tensor(denominator, device=mask.device, dtype=mask.dtype)


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor, clamp: float = 20.0) -> torch.Tensor:
    """Non-negative per-token estimate of KL(policy || reference).

    The log-ratio is clamped before exponentiation so a single outlier token cannot turn the
    whole batch into ``inf`` or ``nan``.
    """
    d = (ref_logp - logp).clamp(-clamp, clamp)
    return d.exp() - d - 1


def clipped_policy_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    denominator: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """PPO-style clipped surrogate. ``advantages`` may be per sequence or per token.

    ``denominator`` lets micro-batches share one normaliser so their gradients add up to the
    full-batch gradient; it defaults to this batch's token count.
    """
    adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
    mask = mask.to(logp.dtype)
    ratio = (logp - old_logp).clamp(-20.0, 20.0).exp()
    unclipped = ratio * adv
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv
    per_token = -torch.minimum(unclipped, clipped)
    total = _as_total(mask, denominator)
    loss = (per_token * mask).sum() / total.clamp(min=1)
    with torch.no_grad():
        stats = {
            "clip_fraction": ((unclipped != clipped).float() * mask).sum()
            / mask.sum().clamp(min=1),
            "ratio_deviation": ((ratio - 1).abs() * mask).sum() / mask.sum().clamp(min=1),
        }
    return loss, stats


def reinforce_loss(
    logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    kl_coef: float,
    denominator: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
    mask = mask.to(logp.dtype)
    kl = kl_k3(logp, ref_logp)
    per_token = -adv * logp + kl_coef * kl
    total = _as_total(mask, denominator)
    return (per_token * mask).sum() / total.clamp(min=1), (kl * mask).sum().detach()


def value_loss(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    clip: float = 0.2,
) -> torch.Tensor:
    clipped = old_values + (values - old_values).clamp(-clip, clip)
    per_token = 0.5 * torch.maximum((values - returns) ** 2, (clipped - returns) ** 2)
    return (per_token * mask).sum() / mask.sum().clamp(min=1)


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not 0.0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)
    margin = chosen_reward - rejected_reward
    loss = -(1 - label_smoothing) * F.logsigmoid(margin) - label_smoothing * F.logsigmoid(-margin)
    return loss, chosen_reward.detach(), rejected_reward.detach()
