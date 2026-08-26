"""Mirror a generation's ORIGINAL bytes into ctx.store for the webhook.

Why this exists
----------------
``ctx.storage`` is NOT available inside an ``@ext.webhook`` handler at all
(confirmed against docs.imperal.io's ``@ext.webhook`` capability table).
``handlers/media_webhook.py``'s ``serve_media`` used to call
``ctx.storage.download(storage_path)`` directly from inside the webhook --
structurally broken, not merely slow. The fix mirrors the original's bytes
into ``ctx.store`` at GENERATION TIME (a real chat-function context, where
``ctx.storage`` genuinely works), so the webhook never touches storage.

Why lookups here use get()/update() by exact id, never query()
------------------------------------------------------------------
docs.imperal.io describes ``ctx.store`` in a NORMAL context as a "per-user
document store" but in a WEBHOOK context as a "system namespace" -- and the
SDK's own StoreClient explains why that distinction actually bites: its
``create()`` and ``query()``/``count()`` calls send ``user_id`` in the
request body (so the backend can scope/filter by identity), but ``get()``
and ``update()`` send NO ``user_id`` at all -- only the exact doc id. A
document created under a real user's identity is therefore invisible to a
``query()`` issued later from the webhook's synthetic ``"__webhook__"``
identity (it gets filtered to __webhook__'s own, empty bucket) -- this was
the actual reason the first version of this mirror never worked, on either
old or brand-new generations. ``get()``/``update()`` by exact id carry no
such filter and already worked for the generation-log lookup in
handlers/media_webhook.py before this file existed -- so the mirror doc's
id is threaded through the same boundary-safe path instead: written onto
the generation-log document via ``update()``, read back via ``get()``.

Why a separate collection
--------------------------
``handlers/panel_history.py`` pages through ``GENERATION_LOG_COLLECTION``
with ``ctx.store.query`` on every history render; if these bytes lived on
that same document, every page load would drag every original along with
it and blow straight through the ~256 KB panel-reply ceiling that file's
own docstring already fought hard to respect.
"""
from __future__ import annotations

import logging

from gemini_config import (
    GENERATION_LOG_COLLECTION, MAX_MIRROR_B64_CHARS, MEDIA_MIRROR_COLLECTION,
)

log = logging.getLogger("gemini.media_mirror")


async def mirror_original(ctx, generation_id: str, data_b64: str, mime_type: str) -> bool:
    """Best-effort: store the original's bytes, then link them to the log doc.

    Returns True when a mirror now exists and is linked, False when it was
    skipped (too large) or failed (a store call errored) -- either way the
    caller already has everything else it needs (storage_path, the log
    entry itself), so a False here only ever degrades serve_media() to an
    honest "no fast link available", never the generation itself.
    """
    if not generation_id or not data_b64:
        return False
    if len(data_b64) > MAX_MIRROR_B64_CHARS:
        log.info(
            "media_mirror: skipping %r (%d b64 chars > %d ceiling) -- no "
            "webhook mirror for this one, only the in-panel download",
            generation_id, len(data_b64), MAX_MIRROR_B64_CHARS,
        )
        return False
    try:
        mirror_doc = await ctx.store.create(MEDIA_MIRROR_COLLECTION, {
            "data_b64": data_b64,
            "mime_type": mime_type,
        })
        await ctx.store.update(
            GENERATION_LOG_COLLECTION, generation_id, {"mirror_doc_id": mirror_doc.id},
        )
        return True
    except Exception as e:  # noqa: BLE001
        log.error("media_mirror: mirror write/link failed for %r: %s", generation_id, e)
        return False


async def read_mirror(ctx, mirror_doc_id: str) -> tuple[str, str] | None:
    """Read a mirrored original back by its OWN doc id -- never by a query.

    ``mirror_doc_id`` comes from the generation-log document's own
    ``mirror_doc_id`` field (see mirror_original above) -- callers must
    resolve that first, not pass a generation_id here.
    """
    if not mirror_doc_id:
        return None
    try:
        doc = await ctx.store.get(MEDIA_MIRROR_COLLECTION, mirror_doc_id)
    except Exception as e:  # noqa: BLE001
        log.error("media_mirror: read failed for %r: %s", mirror_doc_id, e)
        return None
    if doc is None:
        return None
    data_b64 = doc.data.get("data_b64") or ""
    mime_type = doc.data.get("mime_type") or "application/octet-stream"
    if not data_b64:
        return None
    return data_b64, mime_type
