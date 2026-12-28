# KjeldComposer 50M

A small transformer, trained from scratch, that composes classical piano music as
*scores* – notes in bars, for two hands – together with the helper models, the
rules and the web app that turn its output into finished pieces you can read and
listen to.

- **Weights:** [Hugging Face](https://huggingface.co/kristofferkjeldby/KjeldComposer-50M)
- **Try it:** [Hugging Face Space](https://huggingface.co/spaces/kristofferkjeldby/KjeldComposer-50M)

## What is in here

KjeldComposer 50M is the main model: 50.5M parameters, 12 layers, 9 heads,
576-dimensional embeddings, a context of 4,096 tokens and a vocabulary of 504
tokens. It was trained on 2,479 piano scores (10.6M tokens, 109M after
transposing every piece into all keys) and reached a validation loss of 0.5519.

On its own it writes convincing music bar by bar, and pieces that go nowhere. A
finished piece is therefore written by several models taking turns:

| Model | File | Size | Job |
|---|---|---:|---|
| Composer | `composer.safetensors` | 50.5M | Writes the notes |
| Harmony model | `harmony.safetensors` | ~3.5M | Plans the bass step of every bar, left to right |
| Harmony cadence model | `harmony_cadence.safetensors` | ~3.5M | Plans the last bars of a piece |
| Diffusion planner | `harmony_diffusion.safetensors` | ~4.8M | Plans a whole form (period, sonata) at once |
| Cadence model | `cadence.safetensors` | 50.5M | Composer fine-tuned on endings |
| Theme model | `theme.safetensors` | 50.5M | Composer fine-tuned on openings |
| Melody model | `melody.safetensors` | 50.5M | Theme model fine-tuned on song tunes |
| Pianist | `pianist.safetensors` | 4.9M | Performs the score: timing, loudness, pedal |

`melody_fit.json` is a small table used to pick chords for a melody.

## Running the web app

You need Python 3.12 and PyTorch. A GPU helps but is not required.

```
pip install -r requirements.txt
```

Download the weights from [Hugging Face](https://huggingface.co/kristofferkjeldby/KjeldComposer-50M) into `checkpoints/`, then:

```
python app.py
```

and open http://localhost:8765. The app has three tabs:

- **Compose** – a full piece, free or in a classical form, in the key, metre and
  tempo you choose.
- **Melody** – an eight-bar tune, harmonized.
- **Theme** – an eight-bar opening for two hands.

Every piece is shown as sheet music, can be played back by the pianist model, and
can be downloaded as MIDI or MusicXML.

From the command line:

```
python generate.py checkpoints/composer.safetensors --bars 32 --n 3
python generate.py checkpoints/composer.safetensors --key -3 --time 3/4 --seed 7
```

## Training it yourself

The scores are not part of this repository. The scripts download them from their
publishers and build the corpus; see [SOURCES.md](SOURCES.md) for every source
and its licence.

```
# 1. Fetch the sources and build the corpus
python -m corpus.fetch_sources
python -m corpus.pdmx_filter
python -m corpus.fetch_mutopia
python -m corpus.songs_filter
python -m corpus.build_corpus
python -m corpus.prepare

# 2. The composer (about 30 minutes on one rented GPU)
python -m training.base_train

# 3. The fine-tuned models
python -m training.cadence_train --init checkpoints/composer.safetensors
python -m training.theme_train   --init checkpoints/composer.safetensors
python -m training.melody_train  --init checkpoints/theme.safetensors

# 4. The planners and the chord table
python harmony.py train
python harmony.py train --cadence
python harmony_diffusion.py train
python harmonize.py build

# 5. The pianist
python -m corpus.perform_data
python -m training.perform_train
```

The composer and the fine-tuning scripts write `best.safetensors` into their own output
folder; copy it to `checkpoints/` under the name in the table above.

## Files

| File | What it does |
|---|---|
| `tokenizer.py` | Scores to tokens and back |
| `model.py` | The transformer |
| `generate.py` | Sampling, the rules, and the assembly of a piece from all models |
| `harmony.py`, `harmony_diffusion.py` | The two harmony planners |
| `harmonize.py` | Chords for a melody |
| `perform.py` | The pianist model |
| `render.py` | MusicXML and MIDI output |
| `melody.py` | A melody typed in the web app, as tokens |
| `checkpoint.py` | Reads and writes the model files |
| `app.py`, `frontend/` | The web app |
| `corpus/` | Downloads the scores, filters them and builds the training data |
| `training/` | Trains the composer, the fine-tuned models and the pianist |
| `space/` | The wrapper that runs the web app as a Hugging Face Space |

## Limits

This is a hobby research project. The pieces are coherent, well-formed and
pleasant – and not more than that. The model knows the classical piano style of
its corpus (mostly Haydn to Chopin, plus songs) and nothing else.

## Licence

- **Code:** MIT, see [LICENSE](LICENSE).
- **Model weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  – non-commercial, share-alike – because several of the training sources carry
  that licence.
- **Third-party files:** Tone.js (MIT), OpenSheetMusicDisplay (BSD 3-Clause) and
  the Salamander Grand Piano V3 samples by Alexander Holm (CC BY 3.0).

Thanks to the people behind the DCML corpora, PDMX, the Chopin first editions,
ASAP and (n)ASAP, the Humdrum Haydn sonatas, the Mutopia Project and OpenScore
Lieder. Full attribution is in [SOURCES.md](SOURCES.md).
