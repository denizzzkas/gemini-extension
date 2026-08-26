"""Resolve the "Use as reference" panel param into form thumbnails.

Split out of ``handlers/panel_history.py`` to keep both files under the
300-line deploy guideline. Re-exported from ``panel_history`` so the
existing import (``from handlers.panel_history import
_selected_references``) keeps working unchanged.
"""
from __future__ import annotations

from handlers.panel_viewer import CLOSED_SENTINEL, _find_generation

# Cap on references attached at once. Each one renders as a base64 thumbnail
# in the form, so this is a payload guard as much as a usability one; it
# also matches MAX_REFERENCE_IMAGES, the cap the generation call itself
# enforces.
MAX_SELECTED_REFERENCES = 6


async def _selected_references(ctx, refs_param: str) -> list[dict]:
    """Resolve the ``refs`` panel param into thumbnails for the form.

    ``refs_param`` is a comma-separated list of generation ids, set by the
    "Use as reference" button on a history card. It is read from the panel
    params rather than from a dropdown because the choice is made by LOOKING
    at an image, which is the entire point of the redesign.

    Only a CACHED preview is used as the thumbnail -- never a storage
    download. Rendering the form must stay free of media I/O; downloading
    here would put the original bytes of every attached reference into the
    response and reintroduce both the slow load and the payload problem the
    panel had. Records without a cached preview still appear, by label.
    """
    ids = [
        p.strip() for p in (refs_param or "").split(",")
        if p.strip() and p.strip() != CLOSED_SENTINEL
    ]
    if not ids:
        return []

    out: list[dict] = []
    for gen_id in ids[:MAX_SELECTED_REFERENCES]:
        # _find_generation, not ctx.store.get: get() does not send user_id to
        # the gateway, so it is both unscoped and the call that already failed
        # to resolve records elsewhere in this panel. This one is user-scoped.
        doc, _failed = await _find_generation(ctx, gen_id)
        if doc is None:
            continue
        d = doc.data
        cached = d.get("preview_b64")
        mime = d.get("preview_mime") or "image/png"
        label = (d.get("prompt") or "image").strip()
        out.append({
            "id": doc.id,
            "src": f"data:{mime};base64,{cached}" if cached else "",
            "label": (label[:48] + "…") if len(label) > 48 else label,
        })
    return out
