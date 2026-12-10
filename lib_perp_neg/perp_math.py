"""The Perp-Neg combination (Armandpour et al., arXiv 2304.04968), as ComfyUI's PerpNegGuider computes it.

Three predictions of the same noisy latent go in: the positive prompt's, the negative prompt's and the empty
prompt's. The negative prompt's direction is split into the part that lies along the positive prompt's direction
and the part that is perpendicular to it, and only the perpendicular part is pushed away from:

    pos  = positive - empty
    neg  = negative - empty
    perp = neg - (<neg, pos> / |pos|^2) * pos
    out  = empty + cfg * (pos - neg_scale * perp)

At cfg 1 that is `positive - neg_scale * perp`: the positive prediction is not extrapolated at all, which is what
makes the method usable on a distilled model that falls apart above CFG 1.

Two deliberate differences from the ComfyUI node:

* The projection is taken per image. ComfyUI sums the two dot products over the whole batch, so the images of one
  batch share a single coefficient and a batch of four does not make the pictures four separate jobs would.
* The arithmetic runs in float32. A half-precision sum of squares over a latent overflows.
"""

from __future__ import annotations

import torch


def perpendicular(positive: torch.Tensor, negative: torch.Tensor, empty: torch.Tensor):
    """(pos, perp, overlap), all float32.

    `overlap` is the per-image coefficient of the projection, shaped to broadcast: 1 when the negative prompt pulls
    exactly the way the positive one does, 0 when the two are unrelated. With a positive prompt that is itself the
    empty prompt there is no direction to project on; the coefficient is then 0 and the whole negative direction
    counts as perpendicular.
    """
    empty = empty.float()
    pos = positive.float() - empty
    neg = negative.float() - empty

    dims = tuple(range(1, pos.ndim))
    dot = (neg * pos).sum(dim=dims, keepdim=True)
    square = (pos * pos).sum(dim=dims, keepdim=True)
    overlap = dot / square.clamp_min(torch.finfo(torch.float32).tiny)

    return pos, neg - overlap * pos, overlap


def guided(positive: torch.Tensor, negative: torch.Tensor, empty: torch.Tensor, neg_scale: float, cfg) -> torch.Tensor:
    """The Perp-Neg result, float32. `cfg` is a number or a tensor that broadcasts over the batch."""
    pos, perp, _ = perpendicular(positive, negative, empty)
    return empty.float() + cfg * (pos - float(neg_scale) * perp)
