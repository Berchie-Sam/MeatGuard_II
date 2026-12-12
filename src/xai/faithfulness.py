"""
Faithfulness measures for attribution maps (Petsiuk et al., 2018; Adebayo et al., 2018).

All functions take a normalised input tensor of shape (1, C, H, W). By default "removing" a pixel sets it to 0 in
normalised space, i.e. the ImageNet mean colour, which is also the background fill of the cropped images. Because
that fill equals the background, deletion with it can mimic "less meat in the frame". `fill` selects another
baseline (revision R1, reviewer comment 8): "blur" (the image blurred with a Gaussian of sigma 10 px) or "noise"
(i.i.d. standard-normal values in normalised space, i.e. random colours around the ImageNet mean; fixed seed).
"""
import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


FILLS = ("mean", "blur", "noise")
_trapezoid = getattr(np, "trapezoid", None) or np.trapz      # np.trapz was renamed in NumPy 2.0 and later removed


def fill_baseline(image, fill="mean", sigma=10.0, seed=0):
    """The image that perturbed pixels are taken from: mean colour (zeros), a blurred copy, or Gaussian noise."""
    if fill == "mean":
        return torch.zeros_like(image)
    if fill == "blur":
        from torchvision.transforms.functional import gaussian_blur
        k = int(2 * round(3 * sigma) + 1)
        return gaussian_blur(image, kernel_size=[k, k], sigma=[sigma, sigma])
    if fill == "noise":
        g = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(image.shape, generator=g).to(image.device, image.dtype)
    raise ValueError(f"fill must be one of {FILLS}, not {fill!r}")


def _to_hw(attribution, H, W):
    """Attribution map as a float array of shape (H, W); smaller maps are upsampled bilinearly."""
    a = torch.as_tensor(np.asarray(attribution, dtype=np.float32))
    if a.shape != (H, W):
        a = F.interpolate(a[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return a.numpy()


@torch.no_grad()
def perturbation_curve(model, image, attribution, target_class, mode="deletion", steps=10, order=None,
                       batch_size=11, fill="mean"):
    """
    Class probability as pixels are changed in decreasing order of attribution.

    deletion: start from the image and replace the top-ranked pixels with the baseline (`fill`, default mean colour).
    insertion: start from the baseline and restore the top-ranked pixels.
    Returns (fractions t = 0, 1/steps, ..., 1; probabilities f(t)).
    """
    model.eval()
    _, C, H, W = image.shape
    if order is None:
        order = np.argsort(-_to_hw(attribution, H, W).ravel(), kind="stable")
    rank = np.empty(H * W, dtype=np.int64)
    rank[order] = np.arange(H * W)
    rank = torch.as_tensor(rank.reshape(H, W), device=image.device)
    fractions = np.linspace(0.0, 1.0, steps + 1)
    baseline = fill_baseline(image, fill)
    variants = []
    for t in fractions:
        changed = (rank < int(round(t * H * W)))[None, None]          # top-ranked pixels
        if mode == "deletion":
            variants.append(torch.where(changed, baseline, image))
        else:
            variants.append(torch.where(changed, image, baseline))
    batch = torch.cat(variants)
    probs = torch.cat([torch.softmax(model(batch[i:i + batch_size]), dim=1)[:, target_class]
                       for i in range(0, len(batch), batch_size)])
    return fractions, probs.float().cpu().numpy()


def curve_auc(fractions, probs):
    """Normalised area under f(t) on t in [0, 1] (trapezoidal rule), Eq. (6)."""
    return float(_trapezoid(probs, fractions))


def calculate_deletion_auc(model, image, mask, target_class, steps=10):
    """Deletion AUC (lower = more faithful). `mask` is the attribution map."""
    return curve_auc(*perturbation_curve(model, image, mask, target_class, "deletion", steps))


def calculate_insertion_auc(model, image, mask, target_class, steps=10):
    """Insertion AUC (higher = more faithful). `mask` is the attribution map."""
    return curve_auc(*perturbation_curve(model, image, mask, target_class, "insertion", steps))


def random_order_auc(model, image, target_class, mode="deletion", steps=10, repeats=5, seed=0, fill="mean"):
    """Mean AUC for random pixel orderings: the reference a faithful map should beat."""
    rng = np.random.default_rng(seed)
    _, _, H, W = image.shape
    aucs = [curve_auc(*perturbation_curve(model, image, None, target_class, mode, steps,
                                          order=rng.permutation(H * W), fill=fill)) for _ in range(repeats)]
    return float(np.mean(aucs))


def meat_share(attribution, mask):
    """
    Share of positive attribution on the meat (Eq. 7) and the share expected by chance (mask area).
    `mask` is a boolean (H, W) meat mask in the same (cropped) frame as the model input.
    """
    mask = np.asarray(mask, dtype=bool)
    a = np.clip(_to_hw(attribution, *mask.shape), 0, None)
    total = a.sum()
    share = float(a[mask].sum() / total) if total > 0 else float("nan")
    return {"meat_share": share, "mask_area": float(mask.mean())}


def calculate_iou(mask_a, mask_b):
    """
    Intersection over Union between two binary masks.
    """
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return intersection / (union + 1e-7)


def randomization_sanity_check(model, explain, image, target_class, blocks=None, seed=0):
    """
    Cascading model-parameter randomisation (Adebayo et al., 2018).

    Re-initialises the model's blocks one at a time, from the output towards the input, and
    records the Spearman correlation between the original map and the map of the randomised model.
    `explain(model, image, target_class)` must return an attribution map. Correlations that stay high
    indicate a map that does not depend on what the model has learned. `blocks` are module names (dotted names
    allowed, e.g. "body.features.12"); default: the model's top-level children with parameters, output first.
    """
    torch.manual_seed(seed)
    reference = np.asarray(explain(model, image, target_class), dtype=np.float32).ravel()
    randomised = copy.deepcopy(model).eval()
    names = blocks or [n for n, m in reversed(list(randomised.named_children()))
                       if any(True for _ in m.parameters())]
    results = []
    for name in names:
        for module in randomised.get_submodule(name).modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        rho = spearmanr(reference, np.asarray(explain(randomised, image, target_class), dtype=np.float32).ravel())
        results.append({"randomised_up_to": name, "spearman": float(rho.correlation)})
    return results
