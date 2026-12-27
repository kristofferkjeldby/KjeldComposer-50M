---
title: KjeldComposer 50M
emoji: 🎹
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
license: mit
models:
  - kristofferkjeldby/KjeldComposer-50M
short_description: A small transformer that composes classical piano scores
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

This is the card for an alternative setup: a Docker Space without a graphics card,
built from the Dockerfile in this folder with the project's files beside it. (The
published Space uses the ZeroGPU setup in `space/` instead.) Without a graphics
card a tune takes some seconds, a full piece a minute or more. One piece is written
at a time, so you may wait in line. Pieces are kept for an hour and then deleted.

Weights and details: [kristofferkjeldby/KjeldComposer-50M](https://huggingface.co/kristofferkjeldby/KjeldComposer-50M).
The code is MIT licensed; the weights are CC BY-NC-SA 4.0.
