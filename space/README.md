---
title: KjeldComposer 50M
emoji: 🎹
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
models:
  - kristofferkjeldby/KjeldComposer-50M
short_description: Compose classical piano scores using a 50M transformer model
---

# KjeldComposer 50M

A small transformer, trained from scratch, that composes classical piano music as
scores – with helper models that plan the harmony, write the themes and the
endings, and a pianist model that performs the result.

- **Compose** – a full piece, free or in a classical form.
- **Melody** – an eight-bar tune, harmonized.
- **Theme** – an eight-bar opening for two hands.

Every piece is shown as sheet music, can be played back, and can be downloaded as
MIDI or MusicXML.

This Space runs on ZeroGPU: a graphics card is lent to each request, and every
visitor has a daily quota of graphics card time (larger when logged in to
Hugging Face). A tune takes a few seconds, a full piece up to a minute.
Pieces are kept for an hour and then deleted.

Weights and details: [kristofferkjeldby/KjeldComposer-50M](https://huggingface.co/kristofferkjeldby/KjeldComposer-50M).
Code: [github.com/kristofferkjeldby/KjeldComposer-50M](https://github.com/kristofferkjeldby/KjeldComposer-50M).
The code is MIT licensed; the weights are CC BY-NC-SA 4.0.
