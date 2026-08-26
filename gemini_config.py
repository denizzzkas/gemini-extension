"""Gemini API constants and Imperal store collection names."""

# Gemini API (Interactions API — unified generateContent-style surface)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Image model ids (Gemini API "Nano Banana" family, as of 2026-07 —
# ai.google.dev/gemini-api/docs/image-generation). All four share the exact
# same /interactions request/response shape, only the ``model`` field
# changes, so offering a choice is safe/low-risk (unlike video, see below).
MODEL_IMAGE = "gemini-3-pro-image"              # Nano Banana Pro — premium, 4K, up to 5 char-consistency refs
MODEL_IMAGE_FLASH = "gemini-3.1-flash-image"    # Nano Banana 2 — versatile workhorse, up to 4 char-consistency refs
MODEL_IMAGE_FLASH_LITE = "gemini-3.1-flash-lite-image"  # Nano Banana 2 Lite — fastest/cheapest, no multi-ref support
MODEL_IMAGE_LEGACY = "gemini-2.5-flash-image"   # Nano Banana (legacy) — Google recommends Flash Lite instead

# The image models exposed by distinct dedicated generation tools.
# Keys are the exact API model ids; label/description are surfaced to
# Webbee (tool description) and the Panel's model picker.
IMAGE_MODEL_CHOICES: dict[str, dict[str, str]] = {
    MODEL_IMAGE: {
        "label": "Nano Banana Pro (best quality)",
        "description": (
            "Premium: highest quality, 4K resolution, advanced text/brand "
            "accuracy, up to 5 reference images with high character fidelity."
        ),
    },
    MODEL_IMAGE_FLASH: {
        "label": "Nano Banana 2 (balanced)",
        "description": (
            "Versatile generalist: strong speed/cost/quality balance, up to "
            "4K, up to 4 reference images for character consistency."
        ),
    },
    MODEL_IMAGE_FLASH_LITE: {
        "label": "Nano Banana 2 Lite (fastest/cheapest)",
        "description": (
            "Fastest and cheapest option. Not optimized for multiple "
            "reference images or multi-turn sequential editing."
        ),
    },
    MODEL_IMAGE_LEGACY: {
        "label": "Nano Banana (legacy)",
        "description": (
            "Legacy 1024px model. Google recommends Nano Banana 2 Lite "
            "instead for new work; kept for compatibility."
        ),
    },
}

# Video model ids. Gemini Omni Flash is the only model on this same
# /interactions surface; Veo (veo-3.1-generate-preview etc.) uses a
# DIFFERENT, asynchronous predictLongRunning + polling API contract that
# hands back an external video.uri instead of inline bytes. The only
# client-side way to fetch that uri is appending the user's own API key
# to the URL in plain text -- and this extension has no safe way to proxy
# the raw bytes instead (ctx.http text-decodes non-JSON bodies, corrupting
# binary; ctx.storage only serves this extension's own storage). Exposing
# a personal API key in a rendered link is a structural security
# regression, not an acceptable tradeoff -- so Veo is intentionally NOT
# offered here, permanently, not just "not yet".
MODEL_VIDEO = "gemini-omni-flash-preview"   # Gemini Omni Flash — text/image -> video

# ── Output format ────────────────────────────────────────────────────────── #
# The output format is NOT requestable. Per
# ai.google.dev/gemini-api/docs/image-generation the response_format object
# is {"type": "image", "aspect_ratio": ..., "image_size": ...} -- there is no
# mime_type field, and sending one made the API reject every request (that is
# what broke generation entirely). The models return JPEG: verified on live
# generations, whose bytes start ff d8, and every stored record in production
# reports jpeg. An earlier version of this comment asserted PNG and the code
# believed it, so the PNG-only preview path silently produced nothing for
# every real render while the tests stayed green.
#
# JPEG is handled without Pillow (unavailable in production, verified:
# pillow_available=false). A preview needs no inverse DCT: each 8x8 block's DC
# coefficient IS that block's average colour, so reading DC alone yields a
# 1/8-scale thumbnail in a single Huffman pass -- see core/jpeg.py. core/png.py
# still handles PNG, since an uploaded reference image may well be one.
#
# image_size IS requestable and does reduce the render, but not nearly enough
# on its own: a 1K render still measured 1,029,068 base64 chars against a
# ~127,000 ceiling. Hence the local preview in core/preview.py.
IMAGE_SIZE_CHOICES: dict[str, str] = {
    "1K": "1K — default, lightest payload; the size that reliably displays",
    "2K": "2K — sharper, roughly 4x the pixels of 1K",
    "4K": "4K — maximum detail; very large payload, may not display inline",
}
DEFAULT_IMAGE_SIZE = "1K"

# aspect_ratio IS documented as a response_format key alongside image_size
# (ai.google.dev/gemini-api/docs/image-generation, live examples verified
# 2026-08 -- unlike the mime_type key, which is NOT documented there and
# broke every request when sent, see the block above). Values are exactly
# Google's own documented set for the Nano Banana family; square (1:1) stays
# the default since that is what every existing generation already used.
IMAGE_ASPECT_RATIO_CHOICES: dict[str, str] = {
    "1:1": "1:1 — square (default)",
    "2:3": "2:3 — portrait",
    "3:2": "3:2 — landscape",
    "3:4": "3:4 — portrait",
    "4:3": "4:3 — landscape",
    "4:5": "4:5 — portrait",
    "5:4": "5:4 — landscape",
    "9:16": "9:16 — tall portrait, e.g. phone/story",
    "16:9": "16:9 — wide landscape",
    "21:9": "21:9 — ultra-wide",
}
DEFAULT_IMAGE_ASPECT_RATIO = "1:1"

# Gemini Omni Flash (video) only documents TWO aspect_ratio values, not the
# ten above -- a different, smaller set for a different model
# (ai.google.dev/gemini-api/docs/omni, "Control aspect ratio", verified
# 2026-08). Landscape (16:9) is the model's own documented default.
VIDEO_ASPECT_RATIO_CHOICES: dict[str, str] = {
    "16:9": "16:9 — landscape (default)",
    "9:16": "9:16 — portrait",
}
DEFAULT_VIDEO_ASPECT_RATIO = "16:9"

# Which per-model tool generates with which model. The panel's "regenerate"
# button needs this: calling a mismatched image tool would bill the wrong
# price, since Imperal prices a TOOL and these four differ several-fold in
# cost. Kept here rather than derived from the name so the mapping is explicit
# and testable -- a drift test asserts every entry is a really-registered tool.
IMAGE_TOOL_FOR_MODEL: dict[str, str] = {
    MODEL_IMAGE: "generate_image_nano_banana_pro",
    MODEL_IMAGE_FLASH: "generate_image_nano_banana_2",
    MODEL_IMAGE_FLASH_LITE: "generate_image_nano_banana_2_lite",
    MODEL_IMAGE_LEGACY: "generate_image_nano_banana_legacy",
}

# Store collections
GENERATION_LOG_COLLECTION = "gm_generations"

# A separate collection (not a field on the generation doc itself) so that
# listing/paging history (handlers/panel_history.py's ctx.store.query) never
# has to pull these heavy bytes along for the ride -- see that file's own
# ~256 KB panel-reply ceiling this deliberately stays clear of.
MEDIA_MIRROR_COLLECTION = "gm_media_mirror"

# Ceiling (base64 chars) on what gets mirrored into ctx.store at generation
# time for handlers/media_webhook.py to serve later -- see that module's
# docstring for WHY it must read from here and never from ctx.storage.
# ctx.store itself documents "no enforced cap" (docs.imperal.io), but its
# HTTP client still carries a fixed 30s request timeout and nothing here
# has ever verified how large a single store write the gateway will accept
# in practice. 12,000,000 base64 chars (~9 MB raw) comfortably covers every
# still image this extension generates (even 4K); a video over that size
# just does not get a mirror, and the webhook says so honestly instead of
# guessing -- the panel's own in-place download (handlers/panel_html.py,
# which runs in a context where ctx.storage IS available) is unaffected.
MAX_MIRROR_B64_CHARS = 12_000_000

# TEST: signed webhook link to a generation's ORIGINAL file, served OUTSIDE
# the panel RPC envelope (see handlers/media_link.py + handlers/media_webhook.py
# for the full design). MEDIA_LINK_SIGNING_SECRET_NAME is an app-scoped secret
# this extension generates and stores itself on first use -- never shown to
# users, never a value they set. MEDIA_LINK_TTL_SECONDS bounds how long a
# leaked/shared link stays valid, since the webhook has none of the panel's
# per-user auth.
MEDIA_LINK_SIGNING_SECRET_NAME = "media_link_signing_key"
MEDIA_LINK_TTL_SECONDS = 300

# Limits
DEFAULT_HISTORY_LIMIT = 20
MAX_HISTORY_LIMIT = 50

# The panel shows the list itself (zero media I/O -- images load on demand),
# so it can afford a longer window than the chat function's default. A short
# window is why recent generations appeared to be missing entirely.
PANEL_HISTORY_LIMIT = 60
MAX_PROMPT_LEN = 4000

# How many images one form submit / tool call may generate from the SAME
# prompt in one batch. Each extra image is a full extra Gemini API call
# billed to the user's OWN key (Imperal prices this per TOOL CALL, not per
# image -- see handlers/image_core.py's module docstring), so this is
# deliberately small and the panel form shows a cost warning next to it.
MAX_IMAGE_COUNT = 4

# HTTP
REQUEST_TIMEOUT_IMAGE = 60.0
REQUEST_TIMEOUT_VIDEO = 170.0  # video generation is slow; stay under the 180s federal cap
