"""Shared helpers for the generation-detail tests.

Not a test module -- it holds the PNG factory, tree walker, and record seed
that both ``test_panel_detail.py`` and ``test_panel_detail_media.py`` need,
so neither file has to import the other and neither grows past the
300-line limit the deploy validator warns about. Mirrors the existing
``tests/panel_helpers.py`` split for the same reason.
"""
from __future__ import annotations

import random

from gemini_config import GENERATION_LOG_COLLECTION, MODEL_IMAGE_FLASH
from core import png


def _real_png(w: int = 380, h: int = 380) -> bytes:
    """A genuine PNG with noise, so it cannot compress away to nothing."""
    rnd = random.Random(3)
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            row += bytes((
                (x * 255 // w + rnd.randint(-30, 30)) & 0xFF,
                (y * 255 // h + rnd.randint(-30, 30)) & 0xFF,
                ((x * y) % 255),
            ))
        rows.append(bytes(row))
    return png.encode_rgb(rows, w, h)


def _walk(node, acc=None):
    """Flatten a serialized UI tree into a list of dicts."""
    acc = [] if acc is None else acc
    if isinstance(node, dict):
        acc.append(node)
        for v in node.values():
            _walk(v, acc)
    elif isinstance(node, list):
        for item in node:
            _walk(item, acc)
    return acc


def _of_type(tree, type_name):
    return [n for n in _walk(tree) if n.get("type") == type_name]


async def _seed(ctx, *, raw: bytes, model: str = MODEL_IMAGE_FLASH,
                 prompt: str = "a lighthouse in fog", reference_ids=None,
                 kind: str = "image", mime_type: str = "image/png",
                 storage_path: str = "gemini/image/detail-test.png"):
    await ctx.storage.upload(storage_path, raw, content_type=mime_type)
    doc = await ctx.store.create(GENERATION_LOG_COLLECTION, {
        "user_id": ctx.user.imperal_id,
        "kind": kind,
        "prompt": prompt,
        "model": model,
        "storage_path": storage_path,
        "mime_type": mime_type,
        "source": "generated",
        "reference_ids": list(reference_ids or []),
        "created_at": "2026-07-27T10:00:00Z",
    })
    return doc
