"""Fixed, bounded temporal adaptation policy for the protected B0 experiment.

No label participates in inference. Human labels can only veto training JS
support, and unknown remains a rejection decision outside the four classes.
"""
import torch
from torch.nn import functional as F

PROTECTION_CONFIDENCE = 0.9
RESIDUAL_BOUND = 1.0


def constrained_probabilities(adapter, current, histories, base_logits, output_size=512):
    size = (output_size, output_size) if isinstance(output_size, int) else output_size
    logits = F.interpolate(base_logits.detach(), size, mode='bilinear', align_corners=False)
    baseline = logits.softmax(1)
    active = baseline.amax(1) < PROTECTION_CONFIDENCE
    if len(histories) < 2:
        return baseline, baseline, active
    residual = adapter(current.detach(), [h.detach() for h in histories])
    residual = F.interpolate(residual, size, mode='bilinear', align_corners=False)
    residual = residual.tanh() * RESIDUAL_BOUND
    candidate = (logits + residual).softmax(1)
    probabilities = torch.where(active[:, None], candidate, baseline)
    return probabilities, baseline, active


def _masked_mean(values, mask):
    mask = mask.detach().bool()
    count = int(mask.sum().item())
    # Empty supports keep a differentiable zero connected to both JS inputs.
    return (values[mask].mean() if count else values.sum() * 0), count


def weighted_active_ce(probabilities, target, weights, active):
    target = target.detach().long()
    mask = active.detach().bool() & (target >= 0) & (target < probabilities.shape[1])
    count = int(mask.sum().item())
    if not count:
        return probabilities.sum() * 0, 0
    weights = torch.as_tensor(weights, dtype=probabilities.dtype, device=probabilities.device)
    safe_target = target.clamp(0, probabilities.shape[1] - 1)
    logp = probabilities.clamp_min(1e-8).log().gather(1, safe_target[:, None]).squeeze(1)
    per_pixel_weight = weights[safe_target][mask]
    return -(logp[mask] * per_pixel_weight).sum() / per_pixel_weight.sum().clamp_min(1e-8), count


def masked_kl(probabilities, baseline, mask):
    base = baseline.detach().clamp_min(1e-8)
    values = (base * (base.log() - probabilities.clamp_min(1e-8).log())).sum(1)
    return _masked_mean(values, mask)


def masked_js(probabilities, warped_probabilities, mask):
    # Both arguments retain gradients; neither is a pseudo-label teacher.
    p = probabilities.clamp_min(1e-8)
    q = warped_probabilities.clamp_min(1e-8)
    p = p / p.sum(1, keepdim=True)
    q = q / q.sum(1, keepdim=True)
    midpoint = (p + q) * .5
    values = .5 * (p * (p.log() - midpoint.log()) + q * (q.log() - midpoint.log())).sum(1)
    return _masked_mean(values, mask)


def warp_probabilities(probabilities, grid):
    """Backward current-to-previous grid, with pixel-centre align_corners=True."""
    return F.grid_sample(probabilities, grid.detach(), mode='bilinear',
                         padding_mode='zeros', align_corners=True)


def js_support(base, warped_base, current_active, warped_previous_active, geometry_valid, target):
    with torch.no_grad():
        current_confidence, current_class = base.max(1)
        previous_confidence, previous_class = warped_base.max(1)
        strong_conflict = ((current_confidence >= PROTECTION_CONFIDENCE) &
                           (previous_confidence >= PROTECTION_CONFIDENCE) &
                           (current_class != previous_class))
        known_gt = (target >= 0) & (target < base.shape[1])
        contradicts_gt = known_gt & ((current_class != target) | (previous_class != target))
        return (geometry_valid.bool() & (current_active.bool() | warped_previous_active.bool()) &
                ~strong_conflict & ~contradicts_gt).detach()
