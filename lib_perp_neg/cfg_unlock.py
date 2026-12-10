"""Keep the negative prompt box usable at CFG 1 while Perp-Neg is on.

Forge greys the negative prompt out at CFG 1, where it ignores it. Perp-Neg reads it there, so the box has to come
back, without a change to Forge. The mechanism is the one Neo-Krea2-NAG uses: `modules/ui.py` binds
`cfg_scale.change(fn=use_cfg, ...)` once per tab while `create_ui()` runs, and `create_ui()` runs after the
`before_ui` callbacks, so the function can be wrapped before either binding captures it. Gradio hands the function
the slider value only, so the wrapper is swapped between the two bindings (on `img2img_cfg_scale`) to give each tab
its own flag.

Neo-Krea2-NAG wraps the same function, and the two have to stack. Forge runs `before_ui` callbacks in reverse load
order and `after_component` callbacks in load order, so with NAG loaded first (its folder name sorts first) the
txt2img binding is NAG's wrapper around this one, and the img2img binding is this one around NAG's. What keeps
that sound:

* A wrapper here keeps the function it wraps in its closure and never looks it up again, and it never wraps one of
  its own (`_unwrap`).
* A wrapper that is reached while another one of this module is still running answers with Forge's own rule: it
  was reached through NAG's reference to the other tab's wrapper, and its flag is not that tab's. This also ends
  any loop the two extensions could build.
* Before a UI reload (`script_unloaded`) the function found at the first install is put back. Left in place, a
  wrapper of this module would be wrapped again around NAG's stale one on the next load.
* Unticking Enable asks the function the tab's slider is bound to, not this module's own wrapper, so the other
  extension's unlock still counts.

With the load order the other way round (this extension's folder sorting before NAG's) the img2img binding is
NAG's alone: the box still unlocks when Enable is ticked, and greys again when the CFG slider moves at 1.
"""

from __future__ import annotations

import threading
from typing import Any

import gradio as gr

from modules import script_callbacks

TABS = ("txt2img", "img2img")
INNER = "_perp_neg_inner"

_enabled = {tab: False for tab in TABS}
_bound: dict = {}
"""per tab, the function its CFG slider is bound to"""
_base = None
"""`modules.ui.use_cfg` as found at the first install"""
_running = threading.local()


def set_enabled(tab: str, value: bool):
    if tab in _enabled:
        _enabled[tab] = bool(value)


def is_enabled(tab: str) -> bool:
    return _enabled.get(tab, False)


def forge_rule(val):
    """`modules.ui.use_cfg` as Forge ships it."""
    return gr.skip() if val is None else gr.update(interactive=(val > 1.0))


def _unwrap(function):
    while hasattr(function, INNER):
        function = getattr(function, INNER)
    return function


def _wrap(tab: str, inner):
    def use_cfg(val):
        if getattr(_running, "busy", False):
            return forge_rule(val)
        if _enabled.get(tab) and val is not None:
            return gr.update(interactive=True)
        _running.busy = True
        try:
            return inner(val)
        finally:
            _running.busy = False

    setattr(use_cfg, INNER, inner)
    return use_cfg


def unlock_update(tab: str, enabled: bool, cfg_scale: float | None = None):
    """The update for the negative prompt box when the Enable checkbox changes. Unticking hands the box back to
    whatever rules it without this extension (Forge's rule, or NAG's unlock); without the CFG value that cannot be
    known, and the box is left as it is until the slider next moves."""
    set_enabled(tab, enabled)
    if enabled:
        return gr.update(interactive=True)
    bound = _bound.get(tab)
    if cfg_scale is None or bound is None:
        return gr.skip()
    return bound(cfg_scale)


def _install():
    global _base

    from modules import ui as forge_ui

    current = getattr(forge_ui, "use_cfg", None)
    if current is None:
        return
    if _base is None:
        _base = _unwrap(current)
    forge_ui.use_cfg = _wrap("txt2img", _unwrap(current))


def _on_component(component: Any, **kwargs):
    """Fires on each CFG slider, built on the line above its own `.change(fn=use_cfg)`."""
    elem_id = getattr(component, "elem_id", None)
    if elem_id not in ("txt2img_cfg_scale", "img2img_cfg_scale") or _base is None:
        return

    from modules import ui as forge_ui

    current = getattr(forge_ui, "use_cfg", None)
    if current is None:
        return

    if elem_id == "txt2img_cfg_scale":
        _bound["txt2img"] = current
        return

    #   NAG has just put its img2img variant here when it loads first; wrapping what is there keeps its flag.
    #   When this module's txt2img wrapper is still there, the img2img one wraps what that one wraps
    forge_ui.use_cfg = _bound["img2img"] = _wrap("img2img", _unwrap(current))


def _uninstall():
    global _base

    from modules import ui as forge_ui

    if _base is not None and getattr(forge_ui, "use_cfg", None) is not None:
        forge_ui.use_cfg = _base
    _base = None
    _bound.clear()


def register():
    script_callbacks.on_before_ui(_install)
    script_callbacks.on_after_component(_on_component)
    script_callbacks.on_script_unloaded(_uninstall)
