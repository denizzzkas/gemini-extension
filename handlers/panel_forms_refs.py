"""Aspect-ratio glyphs and the reference-image picker for the generation form.

Split out of ``handlers/panel_forms.py`` to keep both files under the
300-line deploy guideline. ``panel_forms`` re-exports everything here so
existing imports (``from handlers.panel_forms import _aspect_glyph`` etc.,
used directly by tests/test_panel.py) keep working unchanged.
"""
from __future__ import annotations

from imperal_sdk import ui

from handlers.panel_viewer import CLOSED_SENTINEL

__all__ = ["_aspect_glyph", "_aspect_options", "_selected_reference_block", "_reference_controls"]


def _aspect_glyph(ratio: str) -> str:
    """A tiny rectangle glyph that visually matches the ratio's real shape.

    Not a per-value hardcoded lookup: the glyph is picked from the actual
    width/height math, so it stays correct for every ratio in either choice
    dict (ten for images, two for video) without maintaining a manual table.
    Plain text glyphs, not ``ui.Icon`` -- ``ui.Select`` options only carry a
    plain string label (see ``imperal_sdk/ui/input_components.py``), so a
    real icon asset cannot ride inside an option at all; these render
    identically everywhere text does, no icon-set lookup required.
    """
    try:
        w_str, h_str = ratio.split(":")
        w, h = float(w_str), float(h_str)
        if h <= 0:
            return "▭"
        r = w / h
    except (ValueError, ZeroDivisionError):
        return "▭"
    if 0.9 <= r <= 1.11:
        return "◻"   # square
    if r >= 1.7:
        return "▬"   # wide/ultra-wide landscape (16:9, 21:9)
    if r > 1:
        return "▭"   # landscape (4:3, 3:2, 5:4)
    return "▯"       # portrait


def _aspect_options(choices: dict[str, str]) -> list[dict]:
    """``ui.Select`` options for an aspect-ratio dict, each prefixed with a
    shape glyph so the picked ratio is legible at a glance, not just as text.
    """
    return [
        {"value": ratio, "label": f"{_aspect_glyph(ratio)} {label}"}
        for ratio, label in choices.items()
    ]


def _selected_reference_block(selected: list[dict]) -> list[ui.UINode]:
    """Thumbnails of the references currently attached, with a way to clear them.

    ``selected`` items are ``{"id", "src", "label"}``. ``src`` may be empty when
    a record has no cached preview yet -- the entry is still shown, by label, so
    an attached reference is never invisible just because its thumbnail is
    missing.
    """
    if not selected:
        return []

    thumbs: list[ui.UINode] = []
    for ref in selected:
        src = ref.get("src") or ""
        if src:
            thumbs.append(ui.Image(
                src=src, alt=ref.get("label", "reference"), width="72px",
            ))
        else:
            thumbs.append(ui.Text(f"• {ref.get('label') or 'image'}", variant="caption"))

    return [
        ui.Text(
            f"Attached reference ({len(selected)}) — the generation will reuse "
            "this image:",
            variant="caption",
        ),
        ui.Stack(children=thumbs, direction="h", gap=2, wrap=True),
        ui.Button(
            label="Clear references",
            variant="ghost",
            icon="X",
            # CLOSED_SENTINEL, not "": the host MERGES a re-fetch's params into
            # the ones already accumulated for this panel, so an empty value
            # cannot remove an existing one -- clearing has to overwrite with a
            # non-empty value that the reader then treats as "none". This is the
            # same reason "Hide" once did nothing while "View" worked.
            on_click=ui.Call("__panel__gemini_quick", refs=CLOSED_SENTINEL),
        ),
    ]


def _reference_controls(selected: list[dict] | None = None) -> list[ui.UINode]:
    """Upload dropzone plus thumbnails of whatever is currently attached.

    ``selected`` is the shape described in :func:`_selected_reference_block`.

    There is deliberately NO dropdown of stored images here. It used to list
    prompt TEXT, which asked the user to recognise a picture from the wall of
    words that produced it. References are now chosen by sight, with the "Use as
    reference" button next to the visible image in the history below.
    """
    selected = selected or []

    # The dropzone's caption is a separate ui.Text rather than FileUpload's own
    # title/hint/show_previews: those keywords exist in the local SDK but the
    # PRODUCTION validator rejects them outright, so using them makes the
    # extension undeployable.
    nodes: list[ui.UINode] = [
        ui.Text("Reference image (optional)", variant="caption"),
        ui.Text(
            "Drop a PNG or JPEG here, or press \"Use as reference\" on any "
            "image in the history below.",
            variant="caption",
        ),
        ui.FileUpload(
            accept="image/png,image/jpeg",
            max_size_mb=12,
            multiple=True,
            max_files=5,
            param_name="files",
            on_upload=ui.Call("upload_reference_image"),
        ),
    ]
    nodes += _selected_reference_block(selected)
    return nodes
