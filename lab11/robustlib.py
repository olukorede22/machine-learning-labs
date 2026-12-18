"""Corruptions and adversarial attacks on images in pixel space [0, 1] (tensors N x C x H x W).

Used by lab11.py (Fashion-MNIST, 1 channel) and project/harden_project.py (GTSRB, 3 channels).
Models given to the attack functions must take [0, 1] pixels (normalisation is done inside the model)."""
import math

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ corruptions (all clipped to [0, 1])
def add_noise(x, sigma, gen=None):
    """Gaussian noise with standard deviation `sigma` (in pixel units, 1.0 = full range)."""
    if sigma <= 0:
        return x
    return (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)


def gaussian_blur(x, radius):
    """Gaussian blur with sigma = radius (same meaning as PIL's GaussianBlur(radius)); radius 0 = unchanged."""
    if radius <= 0:
        return x
    r = max(1, int(math.ceil(3 * radius)))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    k = torch.exp(-t * t / (2 * radius * radius))
    k = k / k.sum()
    c = x.shape[1]
    kh = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kh, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), kv, groups=c)
    return x.clamp(0, 1)


def brightness(x, factor):
    """Multiply pixel values by `factor` (like PIL's ImageEnhance.Brightness), clip to [0, 1]."""
    return (x * factor).clamp(0, 1)


def contrast(x, factor):
    m = x.mean((1, 2, 3), keepdim=True)
    return ((x - m) * factor + m).clamp(0, 1)


# ------------------------------------------------------------------ evaluation helpers
@torch.inference_mode()
def predict(model, X, bs=1000):
    model.eval()
    return torch.cat([model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)])


def accuracy(model, X, Y, bs=1000):
    return float((predict(model, X, bs) == Y).float().mean())


# ------------------------------------------------------------------ attacks
def fgsm(model, x, y, eps):
    """x_adv = clip(x + eps * sign(d loss / d x), 0, 1). The loss is summed (not averaged) so that the
    gradient of a confident sample is not rounded to exactly zero."""
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y, reduction="sum")
    (g,) = torch.autograd.grad(loss, x)
    return (x.detach() + eps * g.sign()).clamp(0, 1)


def pgd(model, x, y, eps, steps=10, alpha=None, gen=None):
    """Projected gradient descent (L-infinity), random start. Stronger than FGSM; used as a sanity check
    that adversarial training with FGSM did not only learn to hide the gradient."""
    alpha = alpha or 2.5 * eps / steps
    xa = (x + (torch.rand(x.shape, generator=gen) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().detach().requires_grad_(True)
        loss = F.cross_entropy(model(xa), y, reduction="sum")
        (g,) = torch.autograd.grad(loss, xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()


def attack_accuracy(model, X, Y, eps, bs=500, kind="fgsm", steps=10, seed=0):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    correct = 0
    for i in range(0, len(X), bs):
        x, y = X[i:i + bs], Y[i:i + bs]
        xa = fgsm(model, x, y, eps) if kind == "fgsm" else pgd(model, x, y, eps, steps, gen=gen)
        with torch.inference_mode():
            correct += (model(xa).argmax(1) == y).sum().item()
    return correct / len(X)
