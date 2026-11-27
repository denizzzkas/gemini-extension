"""Generation forms for the Gemini panels.

Split out of ``handlers/panel.py`` to stay under the 300-line file limit the
deploy validator enforces.

Image and video are switched by a button toggle, not ui.Tabs
---------------------------------------------------------------
Both forms used to be rendered one under the other in the same column, so the
panel opened as a wall of inputs and pushed history off-screen -- even though
only one of the two is ever in use at a time. ``ui.Tabs`` was tried next but
the user reported it did not switch reliably in the real panel host, so
:func:`generation_tabs` now renders two ``ui.Button`` toggles (Image/Video)
targeting a self-call, the same pattern already proven reliable elsewhere in
this panel, and leaves the column to history.

Reference images: chosen by SIGHT, not by prompt text
-----------------------------------------------------
The picker used to be a dropdown of prompt strings, which asked the user to
remember which wall of text produced which image -- unanswerable, and the whole
reason references went unused. Selection now happens where the image is
actually visible: each history card carries "Use as reference", and the form
shows the chosen reference as a THUMBNAIL so there is no doubt what is attached.

The dropdown survives underneath as the control that actually carries the
selection into the form submit (a ``ui.MultiSelect`` pre-selected via
``values=``), because a form submits the values of its own inputs. It is now a
confirmation of a choice already made by eye, not the place the choice is made.

Only SELECTED references are shown as images, deliberately: every thumbnail is
base64 inside the response, and a gallery of a dozen would push the panel past
the payload ceiling that made images fail to render in the first place.
"""
from __future__ import annotations

from imperal_sdk import ui

from handlers.panel_viewer import CLOSED_SENTINEL
from handlers.panel_forms_refs import (  # noqa: F401 -- re-exported
    _aspect_glyph, _aspect_options, _selected_reference_block, _reference_controls,
)

from gemini_config import (
    IMAGE_MODEL_CHOICES, IMAGE_TOOL_FOR_MODEL, MODEL_IMAGE,
    IMAGE_SIZE_CHOICES, DEFAULT_IMAGE_SIZE, MAX_IMAGE_COUNT,
    IMAGE_ASPECT_RATIO_CHOICES, DEFAULT_IMAGE_ASPECT_RATIO,
    VIDEO_ASPECT_RATIO_CHOICES, DEFAULT_VIDEO_ASPECT_RATIO,
)


# _aspect_glyph / _aspect_options / _selected_reference_block /
# _reference_controls moved to handlers/panel_forms_refs.py to keep this
# file under the 300-line guideline; re-imported above so
# `from handlers.panel_forms import _aspect_glyph` (tests/test_panel.py)
# keeps working unchanged.


def _model_toggle(active_model: str) -> ui.UINode:
    """Which image model the form will submit to, picked the SAME way as
    Image/Video: a row of buttons targeting a self-call, not a ``ui.Select``.

    A ``Select`` here would change what VALUE the form carries in its
    ``model`` field, but ``ui.Form(action=...)`` is a fixed string chosen at
    render time -- it does not read the Select's value to decide which tool to
    call. That mismatch meant every submission always hit the SAME tool
    (whatever ``action=`` was hard-coded to) regardless of which model was
    highlighted in the dropdown -- silently billing/using the wrong model.
    Making the model part of the panel's OWN self-call params (like
    ``gen_tab``) lets the button choose which per-model tool the form's
    ``action`` points at, so what you pick is really what runs.
    """
    buttons = []
    for mid, info in IMAGE_MODEL_CHOICES.items():
        buttons.append(ui.Button(
            label=info["label"],
            variant="primary" if mid == active_model else "ghost",
            on_click=ui.Call("__panel__gemini_quick", gen_tab="image", model=mid),
        ))
    return ui.Stack(direction="v", gap=1, children=buttons)


def _image_form(
    selected_references: list[dict] | None = None,
    active_model: str = MODEL_IMAGE,
) -> ui.UINode:
    """The image generation form.

    ``selected_references`` defaults to empty so callers and tests that do not
    care about references keep working; the panel supplies it.

    ``active_model`` picks which of the four priced per-model tools the form
    submits to (see :func:`_model_toggle` for why this is a button row, not a
    dropdown baked into the form).
    """
    selected_ids = [
        r["id"] for r in (selected_references or []) if r.get("id")
    ]
    if active_model not in IMAGE_MODEL_CHOICES:
        active_model = MODEL_IMAGE
    tool = IMAGE_TOOL_FOR_MODEL[active_model]
    return ui.Card(
        title="Generate image",
        subtitle=f"Model: {IMAGE_MODEL_CHOICES[active_model]['label']}",
        content=ui.Stack(direction="v", gap=2, children=[
            _model_toggle(active_model),
            ui.Form(
                children=[
                    ui.TextArea(
                        placeholder="Describe the image you want...",
                        param_name="prompt", rows=3,
                    ),
                    ui.Accordion(
                        sections=[
                            {
                                "id": "advanced_options",
                                "title": "Advanced options (size, ratio, count)",
                                "children": [
                                    ui.Select(
                                        options=[
                                            {"value": size, "label": label}
                                            for size, label in IMAGE_SIZE_CHOICES.items()
                                        ],
                                        value=DEFAULT_IMAGE_SIZE,
                                        param_name="image_size",
                                    ),
                                    ui.Select(
                                        options=_aspect_options(IMAGE_ASPECT_RATIO_CHOICES),
                                        value=DEFAULT_IMAGE_ASPECT_RATIO,
                                        param_name="aspect_ratio",
                                    ),
                                    ui.Select(
                                        options=[
                                            {"value": str(n), "label": f"{n} image" + ("s" if n > 1 else "")}
                                            for n in range(1, MAX_IMAGE_COUNT + 1)
                                        ],
                                        value="1",
                                        param_name="count",
                                    ),
                                    ui.Text(
                                        "⚠️ More than 1 image multiplies the cost -- each "
                                        "extra image is a full separate generation billed to "
                                        "your Gemini API key (e.g. 4 images ≈ 4x the cost of 1).",
                                        variant="caption",
                                    ),
                                ],
                            }
                        ],
                    ),
                    *_reference_controls(selected_references or []),
                ],
                action=tool,
                submit_label=f"Generate with {IMAGE_MODEL_CHOICES[active_model]['label']}",
                # The attached references ride along as a HIDDEN default rather than
                # as a visible picker.
                #
                # The picker used to be a MultiSelect listing PROMPT TEXT, which
                # asked the user to recognise a picture from the wall of words that
                # produced it -- unusable by design, and the reason it is gone.
                # Something still has to submit the ids though, or "Use as
                # reference" would be purely decorative: a form submits the values
                # of its own inputs, and a thumbnail is not an input. ui.Form
                # defaults are exactly that hidden carrier.
                #
                # Sent only when non-empty, and as a LIST, not a joined string:
                # the tool's parameter is list[str] and Pydantic rejects "a,b"
                # outright ("Input should be a valid list") -- verified, not
                # assumed. An empty value is omitted entirely so the field simply
                # defaults rather than arriving present-but-blank.
                defaults=(
                    {"reference_generation_ids": selected_ids}
                    if selected_ids else None
                ),
            ),
        ]),
    )


def _video_form() -> ui.UINode:
    return ui.Card(
        title="Generate video",
        subtitle="Gemini Omni Flash",
        content=ui.Form(
            children=[
                ui.TextArea(
                    placeholder="Describe the video you want...",
                    param_name="prompt", rows=3,
                ),
                ui.Select(
                    options=_aspect_options(VIDEO_ASPECT_RATIO_CHOICES),
                    value=DEFAULT_VIDEO_ASPECT_RATIO,
                    param_name="aspect_ratio",
                ),
            ],
            action="generate_video",
            submit_label="Generate video",
        ),
    )


def generation_tabs(
    selected_references: list[dict] | None = None, active: str = "image",
    active_model: str = MODEL_IMAGE,
) -> ui.UINode:
    """Image and video generation as a manual toggle, not ``ui.Tabs``.

    ``ui.Tabs`` was tried first and did not hold up in the real panel host --
    the user reported it simply not switching. Rather than keep guessing at
    why a component neither of us can inspect client-side misbehaves, this
    replaces it with the same primitive already proven reliable everywhere
    else in this panel: a ``ui.Button`` targeting a self-call with an
    overwritten param, exactly like ``View image``/``Hide``/``Clear
    references``. ``active`` picks which form renders; the two buttons show
    which one is current via ``variant`` (primary = active, ghost = inactive)
    instead of relying on any tab widget's own state.
    """
    active = active if active in ("image", "video") else "image"

    toggle = ui.Stack(direction="h", gap=2, children=[
        ui.Button(
            label="Image",
            variant="primary" if active == "image" else "ghost",
            on_click=ui.Call("__panel__gemini_quick", gen_tab="image"),
        ),
        ui.Button(
            label="Video",
            variant="primary" if active == "video" else "ghost",
            on_click=ui.Call("__panel__gemini_quick", gen_tab="video"),
        ),
    ])
    form = (
        _image_form(selected_references, active_model)
        if active == "image" else _video_form()
    )
    return ui.Stack(direction="v", gap=2, children=[toggle, form])
