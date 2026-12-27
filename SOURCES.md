# Data sources and attribution

KjeldComposer is trained on symbolic piano scores from the collections below.
The raw scores are **not** redistributed in this repository; `fetch_sources.py`
and `pdmx_filter.py` download them from the original publishers.
`build_corpus.py` records the source and licence of every piece in
`data/corpus/corpus.jsonl`.

Because several sources are licensed **CC BY-NC-SA 4.0**, the trained model
weights are released under **CC BY-NC-SA 4.0** (non-commercial, share-alike).
The code in this repository is licensed separately.

| Source | Pieces used* | Licence |
|---|---:|---|
| OpenScore Lieder (voice + piano, melody into right hand) | 1,153 | CC0 |
| PDMX (public-domain MuseScore scores) | 505 | Public domain / CC0 |
| DCML annotated corpora | 411 | CC BY-NC-SA 4.0 |
| The Mutopia Project (score-MIDI) | 219 | Public domain / CC BY / CC BY-SA |
| Chopin first editions (NIFC) | 99 | CC BY 4.0 |
| ASAP dataset (scores) | 68 | CC BY-NC-SA 4.0 |
| Haydn piano sonatas (Humdrum) | 24 | CC BY-NC-SA 4.0 |
| PDMX songs (piano arrangements of free songs) | 0 (1,051 tunes for the melody model, see below) | Public domain / CC0 |
| **Total** | **2,479** | |

\*After removing duplicates across sources and pieces in chorale texture. Of the
2,479 pieces, 2,242 are used for training, 133 for validation and 104 for testing;
the split is by work, so no version of a held-out piece is seen in training.

The **AI pianist** (`perform.py`, the expressive performance model used for
playback) is trained separately, on recorded performances:

| Source | Used for | Licence |
|---|---|---|
| (n)ASAP: note-aligned ASAP (performance MIDI from MAESTRO / Yamaha e-Competition) | timing, dynamics, articulation, pedalling | CC BY-NC-SA 4.0 |

Its weights are likewise released under **CC BY-NC-SA 4.0**.

---

## DCML corpora (Digital and Cognitive Musicology Lab)

MuseScore editions with note tables extracted by the `ms3` library.
Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Authors: Johannes Hentschel, Yannis Rammos, Markus Neuwirth, Martin Rohrmeier (and Fabian C. Moss for the 19th-century piano data report).

| Corpus | Repository | Dataset DOI |
|---|---|---|
| The Annotated Mozart Sonatas | [DCMLab/mozart_piano_sonatas](https://github.com/DCMLab/mozart_piano_sonatas) | [10.5281/zenodo.7424962](https://doi.org/10.5281/zenodo.7424962) |
| Beethoven – Piano Sonatas | [DCMLab/beethoven_piano_sonatas](https://github.com/DCMLab/beethoven_piano_sonatas) | [10.5281/zenodo.7473560](https://doi.org/10.5281/zenodo.7473560) |
| Koželuch – Piano Sonatas | [DCMLab/kozeluh_sonatas](https://github.com/DCMLab/kozeluh_sonatas) | [10.5281/zenodo.14997015](https://doi.org/10.5281/zenodo.14997015) |
| J. C. Bach – Keyboard Sonatas | [DCMLab/jc_bach_sonatas](https://github.com/DCMLab/jc_bach_sonatas) | [10.5281/zenodo.14996292](https://doi.org/10.5281/zenodo.14996292) |
| Chopin – Mazurkas | [DCMLab/chopin_mazurkas](https://github.com/DCMLab/chopin_mazurkas) | [10.5281/zenodo.7473566](https://doi.org/10.5281/zenodo.7473566) |
| Schumann – Kinderszenen | [DCMLab/schumann_kinderszenen](https://github.com/DCMLab/schumann_kinderszenen) | [10.5281/zenodo.7473582](https://doi.org/10.5281/zenodo.7473582) |
| Liszt – Années de Pèlerinage | [DCMLab/liszt_pelerinage](https://github.com/DCMLab/liszt_pelerinage) | [10.5281/zenodo.7473580](https://doi.org/10.5281/zenodo.7473580) |
| Dvořák – Silhouettes | [DCMLab/dvorak_silhouettes](https://github.com/DCMLab/dvorak_silhouettes) | [10.5281/zenodo.7473576](https://doi.org/10.5281/zenodo.7473576) |
| Tchaikovsky – The Seasons | [DCMLab/tchaikovsky_seasons](https://github.com/DCMLab/tchaikovsky_seasons) | [10.5281/zenodo.7473586](https://doi.org/10.5281/zenodo.7473586) |
| Grieg – Lyric Pieces | [DCMLab/grieg_lyric_pieces](https://github.com/DCMLab/grieg_lyric_pieces) | [10.5281/zenodo.7473578](https://doi.org/10.5281/zenodo.7473578) |
| Medtner – Tales | [DCMLab/medtner_tales](https://github.com/DCMLab/medtner_tales) | [10.5281/zenodo.7473528](https://doi.org/10.5281/zenodo.7473528) |
| Rachmaninoff – Variations on a Theme of Corelli, Op. 42 | [DCMLab/rachmaninoff_piano](https://github.com/DCMLab/rachmaninoff_piano) | [10.5281/zenodo.14984155](https://doi.org/10.5281/zenodo.14984155) |

Data reports to cite:

> Hentschel, J., Neuwirth, M., & Rohrmeier, M. (2021). The Annotated Mozart Sonatas: Score, Harmony, and Cadence. *Transactions of the International Society for Music Information Retrieval*, 4(1), 67–80. https://doi.org/10.5334/tismir.63

> Hentschel, J., Rammos, Y., Neuwirth, M., Moss, F. C., & Rohrmeier, M. (2024). An annotated corpus of tonal piano music from the long 19th century. *Empirical Musicology Review*, 18(1), 84–95. https://doi.org/10.18061/emr.v18i1.8903
> *(Beethoven, Chopin, Schumann, Liszt, Dvořák, Tchaikovsky, Grieg, Medtner)*

> Hentschel, J., Rammos, Y., Neuwirth, M., & Rohrmeier, M. (2025). A corpus and a modular infrastructure for the empirical study of (an)notated music. *Scientific Data*, 12(1), 685. https://doi.org/10.1038/s41597-025-04976-z
> *(Koželuch, J. C. Bach, Rachmaninoff; Distant Listening Corpus)*

## PDMX

Public-domain and CC0 scores from MuseScore, filtered by `pdmx_filter.py` to
two-staff Classical/Romantic piano pieces without licence conflicts, including
teaching repertoire (sonatinas, studies, children's pieces) and, from the
Baroque, only small teaching pieces chosen by title (minuets, marches, little
preludes, the Anna Magdalena notebook).
Dataset: [Zenodo 10.5281/zenodo.15571083](https://doi.org/10.5281/zenodo.15571083) ·
Code: [pnlong/PDMX](https://github.com/pnlong/PDMX). The individual scores are
public domain or CC0, as given in PDMX's metadata.

> Long, P., Novack, Z., Berg-Kirkpatrick, T., & McAuley, J. (2025). PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing. *ICASSP 2025 – IEEE International Conference on Acoustics, Speech and Signal Processing*, 1–5. https://doi.org/10.1109/ICASSP49660.2025.10890217

The PDMX authors also ask users to cite:

> Xu, W., McAuley, J., Berg-Kirkpatrick, T., Dubnov, S., & Dong, H.-W. (2024). Generating Symbolic Music from Natural Language Prompts using an LLM-Enhanced Dataset. *arXiv:2410.02084*.

### PDMX songs (piano arrangements of free songs)

**Not in the final corpus.** They were mostly hymn settings -- both hands striking
chords together on every beat -- and the composer copied that texture (plodding
quarter-note melodies, choral block chords). The final corpus also drops
chorale-texture pieces from every other source (`texture.chorale`, 235 pieces).

The songs are still used for one thing: the **melody model** (`melody_train.py`) is
trained on the tunes alone -- the top right-hand note of the first eight bars of
1,051 songs -- without their accompaniment.

`songs_filter.py` adds piano arrangements of songs from PDMX: a melody in the right
hand over an accompaniment in the left. An arrangement is still covered by the
song's own copyright, so only songs whose melodies are free are kept: folk,
traditional and anonymous songs, 19th-century hymns and gospel songs, carols,
lieder, old popular songs and rags. Film, game, anime, pop, rock and cover uploads
are excluded, as are the 20th-century songwriters and titles found by reading the
kept list (`MODERN_NAMES`, `MODERN_TITLES` in `songs_filter.py`). Each piece must
have two staves with both hands playing; at most two arrangements per title.
Listed with their PDMX metadata in `data/pdmx/songs.csv`.

## OpenScore Lieder Corpus

19th-century songs for voice and piano, transcribed by volunteers for OpenScore:
<https://github.com/OpenScore/Lieder> (mirror of
<https://musescore.com/openscore-lieder-corpus>), released under **CC0 1.0**.
The MuseScore files were converted to MusicXML with MuseScore 3.6.2; the tokenizer
merges the sung melody into the piano's right hand (`tokenizer._merge_song`),
so each song becomes a piano piece with the melody on top. Songs for more than one
voice are skipped. Composers, lyricists and IMSLP sources: `data/sources/lieder/meta/`.

> Gotham, M. R. H., & Jonas, P. (2022). The OpenScore Lieder Corpus. In *Proceedings of the Music Encoding Conference 2021*. Humanities Commons.

## The Mutopia Project

Free editions of public-domain music typeset in LilyPond by volunteers:
<https://www.mutopiaproject.org>. `fetch_mutopia.py` downloads the solo
keyboard pieces (piano, or piano/harpsichord) as the score-MIDI LilyPond made
from each edition, plus the LilyPond source (for the pickup and tempo word). The
corpus keeps Classical and Romantic pieces and, from the Baroque, only small
teaching pieces (as for PDMX). Pieces are under Public Domain, CC BY or CC BY-SA
(Creative Commons Attribution / Attribution-ShareAlike, versions 2.0-4.0), set per
piece; `data/sources/mutopia/catalogue.csv` lists every piece used with its title,
composer, licence, source edition and the volunteer who typeset it -- that file is
the attribution for the CC BY / CC BY-SA pieces.

## First Editions of Fryderyk Chopin's Music

> First Editions of Fryderyk Chopin's Music
> Copyright 2017-2021 The Fryderyk Chopin Institute (https://nifc.pl)
> Website: https://chopinscores.org
> Digital scores: https://github.com/pl-wnifc/humdrum-chopin-first-editions
> License: https://creativecommons.org/licenses/by/4.0

*(Attribution exactly as requested by the licence file of the repository.)*
Project lead Marcin Konik, technical lead Craig Stuart Sapp, project manager Jacek Iwaszko.

## ASAP: Aligned Scores and Performances

Only the MusicXML scores are used (not the performances).
Repository: [fosfrancesco/asap-dataset](https://github.com/fosfrancesco/asap-dataset).
Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

> Foscarin, F., McLeod, A., Rigaux, P., Jacquemard, F., & Sakai, M. (2020). ASAP: a dataset of aligned scores and performances for piano transcription. *International Society for Music Information Retrieval Conference (ISMIR)*, 534–541.

## (n)ASAP: note alignments for ASAP (AI pianist)

Score notes aligned to the performed notes of ~1,060 ASAP performances, plus the
pianists' pedalling; used to train the AI pianist (`perform_data.py`).
Repository: [CPJKU/asap-dataset](https://github.com/CPJKU/asap-dataset), branch `nasap_match`.
Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The performance MIDI files come from the MAESTRO dataset (CC BY-NC-SA 4.0),
recorded at the International Piano-e-Competition.

> Peter, S. D., Cancino-Chacón, C. E., Foscarin, F., McLeod, A. P., Henkel, F., Karystinaios, E., & Widmer, G. (2023). Automatic note-level score-to-performance alignments in the ASAP dataset. *Transactions of the International Society for Music Information Retrieval*, 6(1).

> Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2019). Enabling factorized piano music modeling and generation with the MAESTRO dataset. *International Conference on Learning Representations (ICLR)*.

## Haydn piano sonatas (Humdrum)

> A digital edition of Haydn piano sonatas from Universal Edition issue 1-4, vols. 1-4 (1901).
> Copyright (C) 2008-2021 Craig Stuart Sapp.
> Repository: https://github.com/craigsapp/haydn-piano-sonatas
> Licensed with Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

## Software and frontend assets

- [partitura](https://github.com/CPJKU/partitura): reads the (n)ASAP match files and MusicXML scores for the AI pianist (Apache 2.0).
- [music21](https://github.com/cuthbertLab/music21): reads Humdrum files and writes MusicXML (BSD licence).
- [OpenSheetMusicDisplay](https://github.com/opensheetmusicdisplay/opensheetmusicdisplay) 1.8.9: sheet music in the frontend (BSD-3-Clause), bundled in `frontend/vendor/`.
- [Tone.js](https://github.com/Tonejs/Tone.js) 14.7.77: audio playback in the frontend (MIT), bundled in `frontend/vendor/`.
- **Salamander Grand Piano V3** by Alexander Holm, piano samples in `frontend/piano/`
  (the MP3 set distributed with Tone.js examples).
  Licence: [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
