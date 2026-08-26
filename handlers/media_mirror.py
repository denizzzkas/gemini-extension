"""Mirror a generation's ORIGINAL bytes into ctx.store for the webhook.

Why this exists (root cause, confirmed against docs.imperal.io's own
``@ext.webhook`` capability table, not guessed)
------------------------------------------------------------------------
``ctx.storage`` is NOT available inside a ``@ext.webhook`` handler at all --
the docs list it as unavailable there, full stop, independent of any
timeout or race. ``handlers/media_webhook.py``'s ``serve_media`` (behind
"Open original in a new tab", and behind every video link) used to call
``ctx.storage.download(storage_path)`` directly from inside the webhook --
structurally broken, not merely slow. ``ctx.store`` IS documented as
available in a webhook context, so the fix is to write the bytes there
ourselves at GENERATION TIME, while still inside a normal chat-function
context where ``ctx.storage`` genuinely works, and have the webhook read
only from ``ctx.store`` afterwards.

Why a separate collection, and why keyed by generation_id
------------------------------------------------------------
``handlers/panel_history.py`` pages through ``GENERATION_LOG_COLLECTION``
with ``ctx.store.query`` on every history render; if these bytes lived on
that same document, every page load would drag every original along with
it and blow straight through the ~256 KB panel-reply ceiling that file's
own docstring already fought hard to respect.

Why ``query(where=...)``, not ``get``/``ctx.store.set``
------------------------------------------------------------------
``StoreClient.create`` always assigns its OWN random doc id -- there is no
"create with this exact id" call on the real SDK, so a document cannot be
addressed later by ``ctx.store.get(collection, generation_id)`` unless
``generation_id`` happens to equal that random id (it never does).
``StoreClient.set`` looks like the fix but is NOT part of the
``StoreProtocol`` the test-only ``MockStore`` implements (confirmed: it
raises ``AttributeError`` under ``imperal_sdk.testing.MockContext``), so it
cannot be unit-tested either. Both mirror_original and read_mirror instead
store ``generation_id`` as an ordinary field in the document's data and find
it with ``ctx.store.query(collection, where={"generation_id": generation_id})``
-- exactly how ``handlers/panel_history.py`` already looks things up, and
supported identically by both the real client and ``MockStore``.
"""
from __future__ import annotations

import logging

from gemini_config import MAX_MIRROR_B64_CHARS, MEDIA_MIRROR_COLLECTION

log = logging.getLogger("gemini.media_mirror")


async def mirror_original(ctx, generation_id: str, data_b64: str, mime_type: str) -> bool:
    """Best-effort: store the original's base64 bytes for the webhook to serve.

    Returns True when a mirror now exists, False when it was skipped (too
    large) or failed (store write error) -- either way the CALLER already
    has everything else it needs (storage_path, the generation log entry),
    so a False here degrades ``serve_media`` to an honest "no fast link
    available", never a hard failure of the generation itself.
    """
    if not generation_id or not data_b64:
        return False
    if len(data_b64) > MAX_MIRROR_B64_CHARS:
        log.info(
            "media_mirror: skipping %r (%d b64 chars > %d ceiling) -- no "
            "webhook mirror, the panel's own download still works",
            generation_id, len(data_b64), MAX_MIRROR_B64_CHARS,
        )
        return False
    try:
        page = await ctx.store.query(
            MEDIA_MIRROR_COLLECTION, where={"generation_id": generation_id}, limit=1,
        )
        payload = {
            "generation_id": generation_id,
            "data_b64": data_b64,
            "mime_type": mime_type,
        }
        if page.data:
            await ctx.store.update(MEDIA_MIRROR_COLLECTION, page.data[0].id, payload)
        else:
            await ctx.store.create(MEDIA_MIRROR_COLLECTION, payload)
        return True
    except Exception as e:  # noqa: BLE001
        log.error("media_mirror: store write failed for %r: %s", generation_id, e)
        return False


async def read_mirror(ctx, generation_id: str) -> tuple[str, str] | None:
    """Read back a mirrored original -- returns (data_b64, mime_type) or None.

    None means "no mirror" (never generated, too large, or write failed) --
    the caller must have an honest message for that, not assume it means
    the generation itself is missing.
    """
    try:
        page = await ctx.store.query(
            MEDIA_MIRROR_COLLECTION, where={"generation_id": generation_id}, limit=1,
        )
    except Exception as e:  # noqa: BLE001
        log.error("media_mirror: store read failed for %r: %s", generation_id, e)
        return None
    if not page.data:
        return None
    doc = page.data[0]
    data_b64 = doc.data.get("data_b64")
    mime_type = doc.data.get("mime_type") or "application/octet-stream"
    if not data_b64:
        return None
    return data_b64, mime_type
