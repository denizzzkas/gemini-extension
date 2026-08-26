"""The prompt display block: a wrapped, selectable ``ui.Code`` widget.

Split out of ``handlers/panel_html.py`` to keep both files under the
300-line deploy guideline. ``panel_html`` re-exports ``copy_prompt_block``
and ``_WRAP_COLUMNS`` so existing imports (``from handlers.panel_html import
copy_prompt_block``) keep working unchanged.
"""
from __future__ import annotations

from imperal_sdk import ui

__all__ = ["copy_prompt_block"]


def copy_prompt_block(prompt: str) -> ui.UINode | None:
    """Show the whole prompt as a real, selectable text block -- or None.

    Why this replaced the hand-rolled HTML/JS button
    -------------------------------------------------
    Two independent JS-based attempts (an inline ``onclick=`` attribute, then
    a real ``<script>`` tag using ``addEventListener``) both did nothing on a
    real click, with no visible error either time. Cross-checking the ONE
    other hand-built JS widget in this whole codebase
    (``spotify-extension/player_html.py``) for a genuinely proven
    click-driven example turned up nothing: every function it defines
    (``spPlayPause``, ``spNext``, ...) is only ever invoked from Spotify SDK
    *event callbacks*, never from a click inside that widget's own markup --
    its real buttons are native ``ui.Button(on_click=ui.Call(...))`` outside
    the HTML entirely. So there is no confirmed case, anywhere in this
    codebase, of a click handler inside ``ui.Html`` actually firing.

    Also checked three OTHER real, published Marketplace extensions with
    public source (not just this repo) for a working copy-to-clipboard
    pattern -- ``notes`` (dimasickky/imperal-notes), ``matomo``
    (SeeuWHM/imperal-matomo-analytics-extension), and ``github-connector``
    (dimasickky/github-connector): none of them ships any ``<script>``,
    ``onclick``, or ``clipboard.writeText`` call anywhere in their source.
    ``notes`` hits this EXACT problem (handing the user a large text blob)
    and solves it the same way this function now does -- a ``ui.Code`` block
    as the honest, always-working fallback (its own comment tells the user
    to copy from it by hand if a one-click affordance elsewhere doesn't pan
    out). There is no evidence anywhere in the ecosystem that a hand-rolled
    click-to-copy button can work on this surface, so a third JS attempt
    would be superstition, not engineering.

    ``ui.Code`` also has a real chance of a genuine one-click win for free:
    if the Panel's own code-block renderer draws a native copy icon (a
    near-universal convention for code viewers), that fixes this with zero
    extension-side script at all -- worth confirming from a real render
    rather than a fourth guess.

    Wrapped, not raw -- so there is nothing to scroll sideways for
    ------------------------------------------------------------------
    Code blocks conventionally render with ``white-space: pre`` (respecting
    every line break, never reflowing), which is exactly right for actual
    code but means a prompt written as one long paragraph -- the normal
    shape of an image prompt -- would render as one very long line, forcing
    a horizontal scrollbar to read the rest of it. ``ui.Code`` exposes no
    ``wrap`` prop to ask the renderer to reflow it (see
    ``imperal_sdk/ui/display.py``), so the paragraph is wrapped HERE, before
    it ever reaches the renderer, at a conservative fixed column width. That
    makes the no-horizontal-scroll guarantee independent of whatever
    ``white-space`` rule the renderer happens to use.
    """
    if not prompt.strip():
        return None

    return ui.Code(_wrap_for_display(prompt), language="text")


# A column width comfortably narrower than every panel column this can
# render in (sidebar, centre, or the chat reply) -- picked to be readable
# prose width, not a measurement of any specific column's real pixel size.
_WRAP_COLUMNS = 72


def _wrap_for_display(prompt: str) -> str:
    """Hard-wrap ``prompt`` at ``_WRAP_COLUMNS`` so a Code block never needs
    horizontal scrolling, while leaving the user's own paragraph breaks
    (blank lines) intact rather than collapsing them into one block.
    """
    import textwrap

    paragraphs = prompt.split("\n")
    wrapped = [
        textwrap.fill(
            para, width=_WRAP_COLUMNS,
            break_long_words=True, break_on_hyphens=False,
        ) if para.strip() else para
        for para in paragraphs
    ]
    return "\n".join(wrapped)
