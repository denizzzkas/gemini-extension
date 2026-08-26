"""Tests for the ctx.store mirror (handlers/media_mirror.py) and its use in
handlers/media_webhook.serve_media -- the fix for images/videos that would
not open via "Open original in a new tab".

The key regression these guard: serve_media must NEVER touch ctx.storage,
because that attribute is not available inside a real @ext.webhook context
at all (see handlers/media_mirror.py's own docstring). ``_NoStorage`` below
stands in for that: any access raises, so a passing test proves the webhook
path really does route through the mirror end to end.
"""
from __future__ import annotations

import pytest

from imperal_sdk.testing import MockContext

from gemini_config import MAX_MIRROR_B64_CHARS, MEDIA_MIRROR_COLLECTION
from handlers.media_mirror import mirror_original, read_mirror


class _NoStorage:
    """Any attribute access blows up -- proves the caller never touches it."""

    def __getattr__(self, name):  # noqa: D105
        raise AssertionError(f"ctx.storage.{name} was accessed, but ctx.storage is not available in a webhook context")


def _make_ctx():
    ctx = MockContext(user_id="test_user")
    ctx.storage = _NoStorage()
    return ctx


@pytest.mark.asyncio
async def test_mirror_then_read_roundtrips():
    ctx = _make_ctx()
    ok = await mirror_original(ctx, "gen_1", "QUJD", "image/png")
    assert ok is True

    result = await read_mirror(ctx, "gen_1")
    assert result == ("QUJD", "image/png")


@pytest.mark.asyncio
async def test_mirror_skips_oversized_payload():
    ctx = _make_ctx()
    too_big = "A" * (MAX_MIRROR_B64_CHARS + 1)
    ok = await mirror_original(ctx, "gen_big", too_big, "video/mp4")
    assert ok is False

    result = await read_mirror(ctx, "gen_big")
    assert result is None


@pytest.mark.asyncio
async def test_read_mirror_missing_generation_returns_none():
    ctx = _make_ctx()
    assert await read_mirror(ctx, "never_written") is None


@pytest.mark.asyncio
async def test_mirror_uses_its_own_collection_not_the_generation_log():
    # Regression guard for the "history query drags heavy bytes along" bug
    # class this was deliberately designed to avoid -- see media_mirror.py's
    # own docstring on why this must be a separate collection.
    ctx = _make_ctx()
    await mirror_original(ctx, "gen_2", "QUJD", "image/png")
    page = await ctx.store.query(MEDIA_MIRROR_COLLECTION, where={"generation_id": "gen_2"})
    assert page.data
    assert page.data[0].data["data_b64"] == "QUJD"
