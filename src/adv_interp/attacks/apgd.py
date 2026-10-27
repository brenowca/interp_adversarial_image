from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _checkpoints(n_iter: int) -> list[int]:
    """APGD step-size checkpoints w_j = ceil(p_j * n_iter) (Croce & Hein 2020, §3.1):
    p_0 = 0, p_1 = 0.22, p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06)."""
    p = [0.0, 0.22]
    while p[-1] < 1.0:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    w = sorted({math.ceil(round(pj * n_iter, 9)) for pj in p if 0 < pj < 1.0})
    return [x for x in w if 0 < x < n_iter]


# objective(x_normalized, labels) -> (per-image loss to MAXIMIZE, per-image success or None)
Objective = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]]


def apgd_ce_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    n_iter: int = 100,
    n_restarts: int = 1,
    rho: float = 0.75,
    alpha: float = 0.75,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
) -> torch.Tensor:
    """Untargeted APGD-CE, L∞ (Croce & Hein 2020, Algorithm 1). See `apgd_attack`."""
    return apgd_attack(model, images, labels, epsilon, n_iter=n_iter, n_restarts=n_restarts,
                       rho=rho, alpha=alpha, mean=mean, std=std)


def apgd_attack(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    objective: Optional[Objective] = None,
    n_iter: int = 100,
    n_restarts: int = 1,
    rho: float = 0.75,
    alpha: float = 0.75,
    mean: Sequence[float] = _IMAGENET_MEAN,
    std: Sequence[float] = _IMAGENET_STD,
) -> torch.Tensor:
    """Untargeted APGD, L∞ (Croce & Hein 2020, Algorithm 1) on ImageNet-normalized inputs.

    ``objective=None`` is APGD-CE (per-image CE of ``model``). A custom ``objective``
    receives the normalized iterate and the labels and returns the per-image loss to
    maximize and, optionally, a per-image boolean ``success`` (e.g. the P8 adaptive
    objective: wrong label ∧ probe score < τ).

    Output rule: if ``success`` is given, each image returns the LAST iterate (across
    iterations and restarts) that satisfied it; images that never succeed fall back to
    the max-loss iterate below. Without ``success`` the rule is the max-loss iterate.

    Same contract as `pgd_attack`: `images` come from a normalized dataloader; ε, the
    projection and the [0,1] clamp all operate in pixel space; the output is normalized.

    Returns, per image, the iterate with the HIGHEST CE loss across iterations and
    restarts (Algorithm 1's x_max) — never the clean image. This differs from
    AutoAttack's harness, which keeps the clean image for unbroken samples; here every
    image must carry a perturbation so the "attack" family has no ‖Δx‖=0 rows.

    Step-size schedule: η_0 = 2ε, halved at checkpoint w_j (and restart from x_max) if
    (i) the loss increased in ≤ ρ·(w_j − w_{j−1}) of the steps since w_{j−1}, or
    (ii) η was not reduced at w_{j−1} and the best loss did not improve since then.
    Momentum α = 0.75 from the second step on. The random start is uniform in the
    ε-ball (global torch RNG, seeded by the caller, like `pgd_attack`).
    """
    device = images.device
    mean_t = torch.as_tensor(mean, device=device, dtype=images.dtype).view(1, -1, 1, 1)
    std_t = torch.as_tensor(std, device=device, dtype=images.dtype).view(1, -1, 1, 1)

    x01 = (images.detach() * std_t + mean_t).clamp(0.0, 1.0)
    labels = labels.detach()
    b = x01.shape[0]
    view = (b, 1, 1, 1)
    checks = set(_checkpoints(n_iter))

    def project(z):
        return torch.min(torch.max(z, x01 - epsilon), x01 + epsilon).clamp(0.0, 1.0)

    if objective is None:
        def objective(xn, y):
            return F.cross_entropy(model(xn), y, reduction="none"), None

    succ_x = x01.clone()
    has_succ = torch.zeros(b, dtype=torch.bool, device=device)

    def loss_and_grad(z):
        z = z.detach().requires_grad_(True)
        loss, success = objective((z - mean_t) / std_t, labels)
        (grad,) = torch.autograd.grad(loss.sum(), z)
        if success is not None:
            success = success.detach().to(device=device, dtype=torch.bool)
            succ_x[success] = z.detach()[success]
            has_succ[success] = True
        return loss.detach(), grad.detach()

    best_x = x01.clone()
    best_loss = torch.full((b,), -float("inf"), device=device)

    for _ in range(n_restarts):
        x_adv = project(x01 + torch.empty_like(x01).uniform_(-epsilon, epsilon))
        loss, grad = loss_and_grad(x_adv)
        run_best_x, run_best_loss = x_adv.clone(), loss.clone()
        history = [loss]  # history[t] = loss at iterate t (t=0 is the random start)
        eta = torch.full(view, 2.0 * epsilon, device=device, dtype=x01.dtype)
        x_prev = x_adv.clone()
        last_check = 0
        best_at_last_check = run_best_loss.clone()
        reduced_last = torch.zeros(b, dtype=torch.bool, device=device)

        for k in range(n_iter):
            with torch.no_grad():
                a = alpha if k > 0 else 1.0
                z = project(x_adv + eta * grad.sign())
                x_new = project(x_adv + a * (z - x_adv) + (1.0 - a) * (x_adv - x_prev))
                x_prev, x_adv = x_adv, x_new
            loss, grad = loss_and_grad(x_adv)
            history.append(loss)
            improved = loss > run_best_loss
            run_best_x[improved] = x_adv[improved]
            run_best_loss = torch.where(improved, loss, run_best_loss)

            t = k + 1
            if t in checks:
                h = torch.stack(history[last_check : t + 1])  # (t - last_check + 1, b)
                n_up = (h[1:] > h[:-1]).sum(0)
                cond1 = n_up <= rho * (t - last_check)
                cond2 = (~reduced_last) & (best_at_last_check >= run_best_loss)
                reduce = cond1 | cond2
                if reduce.any():
                    eta[reduce] /= 2.0
                    x_adv[reduce] = run_best_x[reduce]
                    _, g = loss_and_grad(x_adv)
                    grad[reduce] = g[reduce]
                reduced_last = reduce
                best_at_last_check = run_best_loss.clone()
                last_check = t

        better = run_best_loss > best_loss
        best_x[better] = run_best_x[better]
        best_loss = torch.where(better, run_best_loss, best_loss)

    out = torch.where(has_succ.view(view), succ_x, best_x)
    return ((out - mean_t) / std_t).detach()
