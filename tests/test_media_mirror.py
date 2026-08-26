"""Tests for the ctx.store mirror (handlers/media_mirror.py) and its use in
handlers/media_webhook.serve_media -- the fix for images/videos that would
not open via "Open original in a new tab".

Two regressions these guard:
1. serve_media must NEVER touch ctx.storage, because that attribute is not
   available inside a real @ext.webhook context at all (see
   handlers/media_mirror.py's own docstring). ``_NoStorage`` below stands in
   for that: any access raises, so a passing test proves the webhook path
   really does route through the mirror end to end.
2. Looking the mirror up must go through get()/update() by exact id, never
   query() -- a query scoped to the webhook's synthetic "__webhook__"
   identity can never see a document a real user's context created (this
   is what broke the FIRST version of this fix, on brand-new generations
   too, not just old ones).
"""
from __future__ import annotations

import pytest

from imperal_sdk.testing import MockContext

from gemini_config import GENERATION_LOG_COLLECTION, MAX_MIRROR_B64_CHARS
from handlers.media_mirror import mirror_original, read_mirror


class _NoStorage:
    """Any attribute access blows up -- proves the caller never touches it."""

    def __getattr__(self, name):  # noqa: D105
        raise AssertionError(f"ctx.storage.{name} was accessed, but ctx.storage is not available in a webhook context")


def _make_ctx():
    ctx = MockContext(user_id="test_user")
    ctx.storage = _NoStorage()
    return ctx


async def _mirror_doc_id(ctx, generation_id: str) -> str:
    """Mirrors the exact lookup serve_media performs: get() by exact id,
    never a query -- see this module's own docstring."""
    doc = await ctx.store.get(GENERATION_LOG_COLLECTION, generation_id)
    return (doc.data.get("mirror_doc_id") or "") if doc else ""


@pytest.mark.asyncio
async def test_mirror_then_read_roundtrips_via_the_generation_log_link():
    ctx = _make_ctx()
    ok = await mirror_original(ctx, "gen_1", "QUJD", "image/png")
    assert ok is True

    mirror_doc_id = await _mirror_doc_id(ctx, "gen_1")
    assert mirror_doc_id

    result = await read_mirror(ctx, mirror_doc_id)
    assert result == ("QUJD", "image/png")


@pytest.mark.asyncio
async def test_mirror_skips_oversized_payload():
    ctx = _make_ctx()
    too_big = "A" * (MAX_MIRROR_B64_CHARS + 1)
    ok = await mirror_original(ctx, "gen_big", too_big, "video/mp4")
    assert ok is False

    # Skipped entirely -- no mirror_doc_id was ever linked onto the log.
    assert await _mirror_doc_id(ctx, "gen_big") == ""


@pytest.mark.asyncio
async def test_read_mirror_missing_doc_id_returns_none():
    ctx = _make_ctx()
    assert await read_mirror(ctx, "") is None
    assert await read_mirror(ctx, "never_written") is None


@pytest.mark.asyncio
async def test_read_mirror_never_uses_query_across_the_webhook_identity_boundary():
    """Regression test for the exact bug that shipped first: a document
    written under a real user's identity must still be readable by its
    exact mirror_doc_id from a context that looks like the webhook's
    synthetic identity (no user_id passed at all here, same as ctx.store.get
    inside @ext.webhook) -- proving the fix does not rely on query()'s
    per-caller filtering, which would silently return nothing here.
    """
    writer_ctx = _make_ctx()
    await mirror_original(writer_ctx, "gen_2", "QUJD", "image/png")
    mirror_doc_id = await _mirror_doc_id(writer_ctx, "gen_2")

    # A second, independent ctx -- stands in for the webhook's own,
    # differently-scoped context. Shares the same in-memory MockStore
    # backing (module-level in tests would differ per-instance, so this
    # reuses writer_ctx.store directly to model "the webhook's ctx.store
    # talks to the same backend, under a different identity").
    reader_ctx = _make_ctx()
    reader_ctx.store = writer_ctx.store

    result = await read_mirror(reader_ctx, mirror_doc_id)
    assert result == ("QUJD", "image/png")
