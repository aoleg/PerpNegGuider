"""The sampling-time half: the extra predictions Perp-Neg needs, and the post-CFG hook that uses them.

Perp-Neg combines three predictions per step: positive, negative and empty prompt. Forge makes the positive one,
and the negative one too when CFG is above 1. Whatever is missing is predicted here, through Forge's own
`calc_cond_uncond_batch`, so ControlNet, LoRA patches, the low-VRAM batching and every other extension's
`model_function_wrapper` apply to the extra passes exactly as they do to Forge's own.

The extra passes are sent as *unconditional* rows, one call per prompt. That is the label extensions key on
(`transformer_options["cond_or_uncond"]`): NegPiP's per-token rows and NAG's attention guidance belong to the
positive prompt and must not land on the negative or the empty one. A call with unconditional rows only is nothing
new to them, since Forge makes one whenever the two prompts cannot share a batch (different token counts, low
memory, "Batch Cond/Uncond" off).

The hook is a `sampler_post_cfg_function`, and it returns Forge's own result plus a correction instead of a result
of its own, so Rescale CFG, MaHiRo or another post-CFG extension keeps working next to it:

* CFG 1 (Forge made no negative prediction): the correction is `-neg_scale * perp`.
* CFG above 1 (Forge's negative prediction is reused): the correction is the Perp-Neg result minus the plain CFG
  result, so the sum is ComfyUI's PerpNegGuider at that cfg.

Auto: the three predictions differ most while the picture is still being laid out and agree more and more after
that, so the correction shrinks step by step until it changes nothing, while the extra passes cost the same. With
`auto_share` set, the pass stops guiding (and stops paying for the extra passes) once the correction of every
image has fallen below that share of the largest one the pass has seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import perp_math


@dataclass
class Guidance:
    """One sampling pass's settings, conditioning and counters. The hook reads and writes nothing else."""

    neg_scale: float
    start: float = 0.0
    end: float = 1.0

    negative: Any = None
    """Forge prompt schedules of the negative prompt: set for a pass at CFG 1, where Forge predicts no negative.
    None for a pass above CFG 1, whose negative prediction is Forge's own."""
    empty: Any = None
    """Forge prompt schedules of the empty prompt."""

    where: Callable[[], tuple] | None = None
    """() -> (step, total steps) of the sampler, or None when the sampler cannot be asked."""
    log: Any = None
    """where the console lines go; None keeps the pass silent"""
    name: str = ""
    """which pass this is, for the console line; empty for the first pass"""

    auto_share: float = 0.0
    """Auto: stop guiding once the correction is below this share of the pass's largest one. 0 = never stop."""
    peak: Any = None
    """the largest correction of the pass so far, per image"""
    stopped: bool = False
    stopped_at: int | None = None
    """the model step whose correction was the last one"""
    stopped_share: float = 0.0
    last_share: float | None = None
    """the latest correction as a share of the largest one"""
    skipped: int = 0
    """model steps left alone after the automatic stop"""

    calls: int = 0
    guided: int = 0
    extra_passes: int = 0
    left_alone: int = 0
    """steps inside the window that Forge ran without a negative prompt (Skip Early CFG, NGMS)"""
    overlap_sum: float = 0.0
    push_sum: float = 0.0
    said: set = field(default_factory=set)

    def say(self, key: str, message: str, level: str = "warning"):
        """Once per pass, not once per step."""
        if key in self.said or self.log is None:
            return
        self.said.add(key)
        getattr(self.log, level)(f"Perp-Neg: {message}")

    def position(self) -> tuple[int, float | None]:
        """(step, fraction of the pass done), the fraction None when the sampler cannot be asked."""
        try:
            step, total = self.where()
            step, total = int(step), int(total)
        except Exception:  # noqa: BLE001 - a sampler this extension does not know loses the window, not the run
            return 0, None
        if total <= 0:
            return step, None
        return step, step / total

    def in_window(self, fraction: float | None) -> bool:
        if fraction is None:
            if self.start > 0.0 or self.end < 1.0:
                self.say("window", "Start and End ignored: the sampler does not report its step")
            return True
        if self.start > 0.0 and fraction < self.start:
            return False
        if self.end < 1.0 and fraction >= self.end:
            return False
        return True

    def watch(self, correction: torch.Tensor) -> None:
        """Auto: note this step's correction, and stop the pass when it is small next to the largest one."""
        if self.auto_share <= 0.0:
            return
        size = correction.float().flatten(1).norm(dim=1)
        if self.peak is None or self.peak.shape != size.shape:
            self.peak = size
            self.last_share = 1.0
            return
        self.peak = torch.maximum(self.peak, size)
        share = size / self.peak.clamp_min(torch.finfo(torch.float32).tiny)
        self.last_share = float(share.max())
        #   a batch stops together: the extra passes are run for the whole batch or not at all
        if bool(torch.all(share < self.auto_share)):
            self.stopped = True
            self.stopped_at = self.calls
            self.stopped_share = float(share.max())

    def summary(self) -> str | None:
        if not self.guided:
            return None
        overlap = self.overlap_sum / self.guided
        push = self.push_sum / self.guided
        text = f"guided {self.guided} of {self.calls} steps (+{self.extra_passes} passes)"
        if self.stopped:
            text += ", stopped by Auto"
        text += f"; overlap {overlap:.2f}, push {push:.2f}x"
        if not self.stopped and self.auto_share > 0.0 and self.last_share is not None:
            #   Auto was on and found the push too large to stop at
            text += f", still {self.last_share:.0%} of peak"
        return text


def edit_strength(cond, x: torch.Tensor):
    """What `sampling_function_inner` multiplies the CFG scale by: the summed conditioning strengths, per image
    when the conditioning rows are grouped by shape. 1.0 on anything it cannot read."""
    try:
        if any("batch_indices" in item for item in cond):
            strength = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
            for item in cond:
                strength[item.get("batch_indices", slice(None))] += item.get("strength", 1)
            return strength.reshape((-1,) + (1,) * (x.ndim - 1))
        return float(sum(item.get("strength", 1) for item in cond))
    except Exception:  # noqa: BLE001 - a structure another extension has rewritten
        return 1.0


def compile_like(schedules, step: int, like) -> list:
    """Forge's compiled conditioning of a prompt at this step, carrying what Forge attaches to its own negative
    prompt before sampling: the ControlNet chain and an inpainting model's image conditioning, both read off the
    positive conditioning of this very step."""
    from backend.sampling import sampling_function
    from modules import prompt_parser

    #   by the name the sampler itself calls, looked up now: NegPiP replaces it to carry its per-token rows
    compiled = sampling_function.compile_conditions(prompt_parser.reconstruct_cond_batch(schedules, step))

    reference = like[0] if like else {}
    control = reference.get("control")
    concat = reference.get("model_conds", {}).get("c_concat")
    for item in compiled:
        if control is not None:
            item["control"] = control
        if concat is not None:
            item["model_conds"]["c_concat"] = concat
    return compiled


def predict(model, conds: list, x: torch.Tensor, sigma: torch.Tensor, model_options: dict) -> torch.Tensor:
    """The model's prediction for `conds`, run as unconditional rows through Forge's own batching."""
    from backend.sampling.sampling_function import calc_cond_uncond_batch

    _, prediction = calc_cond_uncond_batch(model, [], conds, x, sigma, model_options)
    return prediction


def uses_context_windows(x: torch.Tensor) -> bool:
    """Whether Forge splits this latent into context windows (video models). The extra passes would have to be
    windowed the same way, and this prototype does not do it."""
    try:
        from backend.args import dynamic_args

        handler = getattr(dynamic_args, "context_handler", None)
        return bool(getattr(handler, "should_use_context", lambda *args: False)(x))
    except Exception:  # noqa: BLE001
        return False


def make_hook(guidance: Guidance):
    @torch.inference_mode()
    def perp_neg_hook(args):
        denoised = args["denoised"]
        guidance.calls += 1

        if guidance.stopped:
            guidance.skipped += 1
            return denoised

        step, fraction = guidance.position()
        if not guidance.in_window(fraction):
            return denoised

        positive = args["cond_denoised"]
        forge_negative = args["uncond_denoised"]
        x = args["input"]
        sigma = args["sigma"]
        model = args["model"]
        model_options = args["model_options"]

        if uses_context_windows(x):
            guidance.say("context", "not applied: models sampled in context windows are not supported")
            return denoised

        #   at CFG 1 Forge drops the negative pass and leaves zeros behind, not None
        has_forge_negative = forge_negative is not None and bool(torch.any(forge_negative))

        if has_forge_negative:
            negative = forge_negative
        elif guidance.negative is not None:
            negative = predict(model, compile_like(guidance.negative, step, args["cond"]), x, sigma, model_options)
            guidance.extra_passes += 1
        else:
            #   a pass above CFG 1 in which Forge ran this step without the negative prompt on purpose
            #   (Skip Early CFG, NGMS): the user asked for no negative prompt here
            guidance.left_alone += 1
            return denoised

        empty = predict(model, compile_like(guidance.empty, step, args["cond"]), x, sigma, model_options)
        guidance.extra_passes += 1

        pos, perp, overlap = perp_math.perpendicular(positive, negative, empty)
        push = guidance.neg_scale * perp

        if has_forge_negative:
            scale = float(args["cond_scale"]) * edit_strength(args["cond"], x)
            c = positive.float()
            u = forge_negative.float()
            delta = (empty.float() + scale * (pos - push)) - (u + (c - u) * scale)
        else:
            delta = -push

        guidance.guided += 1
        guidance.overlap_sum += float(overlap.mean())
        guidance.push_sum += float(push.norm() / pos.norm().clamp_min(1e-12))
        guidance.watch(delta)

        return denoised + delta.to(denoised.dtype)

    return perp_neg_hook
