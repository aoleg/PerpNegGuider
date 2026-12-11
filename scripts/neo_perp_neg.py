"""
Perp-Neg guidance for Forge Neo: a negative prompt that works at CFG 1, on any model.

A port of what ComfyUI's PerpNegGuider node does (comfy_extras/nodes_perpneg.py; Armandpour et al.,
arXiv 2304.04968). A distilled model runs at CFG 1, where Forge skips the negative pass and ignores the negative
prompt. Perp-Neg predicts the negative prompt and the empty prompt as well, takes the part of the negative
direction that is perpendicular to the positive direction, and pushes the positive prediction away from it. The
positive prediction itself is not extrapolated, so the model stays at CFG 1.

It works on model outputs only, so it needs nothing from the architecture. The price is two extra model passes per
step at CFG 1 (three passes instead of one), and one extra pass above CFG 1.

* lib_perp_neg/perp_math.py   the combination
* lib_perp_neg/guidance.py    the extra passes and the post-CFG hook
* lib_perp_neg/cfg_unlock.py  un-greys the negative prompt box at CFG 1 while this is on
"""

import math
from functools import partial

import gradio as gr
import torch

import lib_perp_neg
from lib_perp_neg import DEFAULT_SCALE, MAX_SCALE, cfg_unlock, clamp
from lib_perp_neg.guidance import Guidance, make_hook

from modules import prompt_parser, script_callbacks, scripts, sd_samplers
from modules.processing import logger

cfg_unlock.register()

SCALE = "Perp-Neg scale"
START = "Perp-Neg start"
END = "Perp-Neg end"
AUTO = "Perp-Neg auto stop"


def _slot():
    return [None, None, None]


class PerpNegGuidance(scripts.Script):
    sorting_priority = 16

    #   class attributes: `postprocess` is not guaranteed to see the instance the sampling hooks ran on
    passes: list = []
    """the Guidance of every sampling pass of the running job, for the summary line"""
    reason: str | None = None
    """the stand-down being reported, so it is said once and not once per image"""
    debug: bool = False
    """Debug info is ticked for the running job: the console lines are printed"""
    caches: dict = {}
    """Forge-style conditioning caches, one slot per (prompt kind, pass)"""

    def __init__(self):
        super().__init__()

        self._tab = "txt2img"
        self._cfg_scale = None
        self._negative_prompt = None

    def title(self):
        return "Perp-Neg Guidance"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def after_component(self, component, **kwargs):
        #   exact ids: `txt2img_distilled_cfg_scale` and `img2img_image_cfg_scale` also end in "_cfg_scale"
        elem_id = getattr(component, "elem_id", None)

        if elem_id in ("txt2img_cfg_scale", "img2img_cfg_scale"):
            self._cfg_scale = component
        elif elem_id in ("txt2img_neg_prompt", "img2img_neg_prompt"):
            self._negative_prompt = component

    def ui(self, is_img2img):
        self._tab = "img2img" if is_img2img else "txt2img"

        with gr.Accordion(label=self.title(), open=False, elem_id=self.elem_id("accordion")):
            enable = gr.Checkbox(False, label="Enable", elem_id=self.elem_id("enable"))

            gr.Markdown(
                "A negative prompt that works at **CFG 1**, on any model: the **negative prompt box** is pushed "
                "away from, sideways to what the prompt asks for. Each step then runs the model three times "
                "instead of once. Above CFG 1 it replaces the usual negative prompt handling and costs one extra pass."
            )

            scale = gr.Slider(
                minimum=0.0,
                maximum=MAX_SCALE,
                value=DEFAULT_SCALE,
                step=0.05,
                label="Negative scale",
                info="how hard to push away from the negative prompt; 0 switches it off",
                elem_id=self.elem_id("scale"),
            )

            with gr.Row():
                start = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.01,
                    label="Start",
                    info="fraction of the steps; 0 = from the first step",
                    elem_id=self.elem_id("start"),
                )
                end = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=1.0,
                    step=0.01,
                    label="End",
                    info="1 = to the last step; lower saves the extra passes of the late steps",
                    elem_id=self.elem_id("end"),
                )

            auto = gr.Checkbox(
                True,
                label="Auto: stop when the negative prompt has done its work",
                info="the push fades as the picture settles; guiding stops, and the extra passes with it, once the push is a small share of its largest. End still applies",
                elem_id=self.elem_id("auto"),
            )

            apply_to_hr = gr.Checkbox(True, label="Apply to the Hires. fix pass", elem_id=self.elem_id("hires"))

            debug = gr.Checkbox(False, label="Debug info", info="print what was done to the console, one line per picture", elem_id=self.elem_id("debug"))
            #   off at every start: a diagnostic switch is not a preference
            debug.do_not_save_to_config = True

        self._wire_cfg_unlock(enable)

        self.infotext_fields = [
            (enable, lambda d: SCALE in d),
            (scale, SCALE),
            (start, START),
            (end, END),
            #   a picture made with this extension and without the key was made with every step guided
            (auto, lambda d: (AUTO in d) if SCALE in d else None),
        ]

        #   newer arguments go last: an API caller that sends only the first five keeps working
        return [enable, scale, start, end, apply_to_hr, auto, debug]

    def _wire_cfg_unlock(self, enable):
        """The CFG slider's own event is covered by `cfg_unlock`; ticking Enable fires no CFG event, so the
        checkbox pushes the update itself."""
        if self._negative_prompt is None:
            return

        inputs = [enable] if self._cfg_scale is None else [enable, self._cfg_scale]

        enable.change(
            fn=partial(cfg_unlock.unlock_update, self._tab),
            inputs=inputs,
            outputs=[self._negative_prompt],
            queue=False,
            show_progress=False,
        )

        #   ui-config.json is applied to `enable.value` after `ui()` has run
        tab = self._tab
        script_callbacks.on_app_started(lambda demo, app: cfg_unlock.set_enabled(tab, bool(enable.value)))

    # ============================================================================ #

    @classmethod
    def _stand_down(cls, message: str, level: str = "warning"):
        """Standing down looks exactly like working with nothing to do, so Debug info says it; once per reason."""
        if cls.debug and cls.reason != message:
            cls.reason = message
            getattr(logger, level)(f"Perp-Neg: not applied: {message}")
        return None

    def process(self, p, enable, scale, start, end, apply_to_hr, auto=True, debug=False, *args, **kwargs):
        cls = PerpNegGuidance

        #   an interrupted job never reaches `postprocess`
        cls.passes = []
        cls.debug = bool(debug)
        cfg_unlock.set_enabled(self._tab, bool(enable))

        if not enable:
            cls.reason = None
            return

        scale = clamp(scale, 0.0, MAX_SCALE, DEFAULT_SCALE)
        start = clamp(start, 0.0, 1.0, 0.0)
        end = clamp(end, 0.0, 1.0, 1.0)
        if scale <= 0.0 or start >= end:
            return

        p.extra_generation_params[SCALE] = scale
        if start > 0.0:
            p.extra_generation_params[START] = start
        if end < 1.0:
            p.extra_generation_params[END] = end
        if auto:
            p.extra_generation_params[AUTO] = lib_perp_neg.AUTO_SHARE

    def process_before_every_sampling(self, p, enable, scale, start, end, apply_to_hr, auto=True, debug=False, *args, **kwargs):
        cls = PerpNegGuidance

        if not enable:
            return

        hires = bool(getattr(p, "is_hr_pass", False))
        if hires and not apply_to_hr:
            return

        scale = clamp(scale, 0.0, MAX_SCALE, DEFAULT_SCALE)
        start = clamp(start, 0.0, 1.0, 0.0)
        end = clamp(end, 0.0, 1.0, 1.0)

        if scale <= 0.0:
            return cls._stand_down("Negative scale is 0", "info")
        if start >= end:
            return cls._stand_down("Start is not below End")

        negatives = [str(text or "") for text in self._negative_prompts(p, hires)]
        if not any(text.strip() for text in negatives):
            return cls._stand_down("the negative prompt is empty", "info")

        cfg = float((getattr(p, "hr_cfg", None) if hires else getattr(p, "cfg_scale", None)) or 1.0)
        at_cfg1 = math.isclose(cfg, 1.0)

        try:
            with torch.inference_mode():
                empty = self._schedules(p, "empty", [""] * len(negatives), hires)
                #   above CFG 1 Forge predicts the negative prompt itself, and that prediction is reused
                negative = self._schedules(p, "negative", negatives, hires) if at_cfg1 else None
        except Exception:
            #   a failure, not a report: said with or without Debug info
            logger.exception("Perp-Neg: not applied: could not encode the prompts for this model")
            cls.reason = None
            return

        guidance = Guidance(
            neg_scale=scale,
            start=start,
            end=end,
            negative=negative,
            empty=empty,
            where=partial(self._where, p),
            log=logger if cls.debug else None,
            name="Hires. fix" if hires else "",
            auto_share=float(lib_perp_neg.AUTO_SHARE) if auto else 0.0,
        )

        unet = p.sd_model.forge_objects.unet.clone()
        unet.set_model_sampler_post_cfg_function(make_hook(guidance))
        p.sd_model.forge_objects.unet = unet

        cls.passes.append(guidance)
        cls.reason = None

    @staticmethod
    def _negative_prompts(p, hires: bool) -> list:
        """The negative prompts of this batch, one per image, as Forge would encode them for this pass."""
        prompts = getattr(p, "hr_negative_prompts", None) if hires else None
        if not prompts:
            prompts = getattr(p, "negative_prompts", None)
        if not prompts:
            prompts = [getattr(p, "negative_prompt", "") or ""] * max(1, int(getattr(p, "batch_size", 1) or 1))
        return list(prompts)

    @staticmethod
    def _where(p) -> tuple:
        denoiser = getattr(getattr(p, "sampler", None), "model_wrap_cfg", None)
        return denoiser.step, denoiser.total_steps

    def _schedules(self, p, kind: str, texts: list, hires: bool):
        """The prompt schedules Forge itself would build for a negative prompt of this pass (processing.py,
        `setup_conds` and `calculate_hr_conds`), through Forge's own cache logic with slots of this extension's
        own. Encoding through the model's negative path matters: on an editing model the positive path consumes
        the reference images."""
        cls = PerpNegGuidance
        caches = [cls.caches.setdefault((kind, hires), _slot())]

        if hires:
            prompts = prompt_parser.SdConditioning(texts, width=p.hr_upscale_to_x, height=p.hr_upscale_to_y, is_negative_prompt=True, distilled_cfg_scale=p.hr_distilled_cfg)
            sampler_config = sd_samplers.find_sampler_config(p.hr_sampler_name or p.sampler_name)
            steps = p.hr_second_pass_steps or p.steps
            hires_steps = sampler_config.total_steps(steps) if sampler_config else steps
            return p.get_conds_with_caching(prompt_parser.get_learned_conditioning, prompts, p.firstpass_steps, caches, p.hr_extra_network_data, hires_steps)

        prompts = prompt_parser.SdConditioning(texts, width=p.width, height=p.height, is_negative_prompt=True, distilled_cfg_scale=p.distilled_cfg_scale)
        steps = getattr(p, "firstpass_steps", None) or p.steps
        return p.get_conds_with_caching(prompt_parser.get_learned_conditioning, prompts, steps, caches, p.extra_network_data)

    def postprocess(self, p, processed, enable, *args):
        cls = PerpNegGuidance

        if enable and cls.debug:
            for guidance in cls.passes:
                tag = f"Perp-Neg, {guidance.name}" if guidance.name else "Perp-Neg"
                summary = guidance.summary()
                if summary:
                    logger.info(f"{tag}: {summary}")
                elif guidance.calls:
                    logger.warning(f"{tag}: no step guided: Start and End left none, or Forge ran every step without the negative prompt")
                if guidance.left_alone:
                    logger.info(f"{tag}: {guidance.left_alone} steps not guided: Forge ran them without the negative prompt (Skip Early CFG, NGMS)")

        cls.passes = []
