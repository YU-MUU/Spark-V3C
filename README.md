# V3C

An attempt to build recognition out of one operation: comparing bytes for
exact equality. Everything else — indexes, gaps, negations, groups, wholes,
prediction — is supposed to grow from that.

**Software** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24746215.svg)](https://doi.org/10.5281/zenodo.24746215)  
**Paper** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24746451.svg)](https://doi.org/10.5281/zenodo.24746451)

> **Status: research prototype.** No hardware. All experiments run on
> synthetic imagery and on video files. Nothing here is a product.

## What is here

```text
Body/v3b.py      the judgment core: zones, exact matching, indexes, gaps,
                 negation, labels, rewards, C groups, W wholes, prediction
Body/field.py    the encoder: pixels → fixed-length units; approximate equality
sim3d.py         a small 3D world: ray-traced frames + a two-degree-of-freedom body
run_*.py         experiments that produce the numbers in RESULTS.md
tests/           unit tests for the core
```

## Paper

*Recognition from Exact Comparison, with an Approximate Predictor* —
<https://doi.org/10.5281/zenodo.24746451> (version: <https://doi.org/10.5281/zenodo.24746452>).

## Demo

![demo](poster.png)

24 seconds in a simulated room, 10 frames per second. Left: the camera.
Right: the sixteen units of the current frame, green if the unit matched an
existing record, red if it opened a gap. The counts below the grid are the
number of similarity groups, wholes, and the share of predictions whose
candidate set contained the observed byte.

The high match rate late in the clip is because the world is one room
viewed repeatedly, not because the system generalises. Turning frames are
where the gaps appear.

Video: [`demo_v3c.mp4`](demo_v3c.mp4) · GIF: `demo_v3c.gif` (repository only)

Reproduce with:

```bash
python demo_v3c.py    # writes demo_v3c.mp4, demo_v3c.gif, poster.png
```

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests      # core tests
python run_sim3d.py                       # 24 s in a simulated room
python bench_angle.py                     # synthetic rotation, noise sweep
```

## What the core does

```text
present an observation      store (zone, time, bytes), compare with the same zone
  match                     add an index; move nothing
  no match                  add a negative index and record a gap
gap                         an affirmative statement that the data are insufficient
negation                    old record moves to N, the reason stays in A
reward                      only two events: gap opens (−1), gap closes (+2)
```

On top of that, three extensions:

```text
C groups    already-indexed records that are most similar to each other
W wholes    a C group with ≥2 members, taken as one whole (a shape)
prediction  per-byte candidate sets from context + motion state
```

Approximate equality (`Body/field.py: approx_same`) is used **only** for
prediction and module agreement. Judgment itself stays exact.

## Results

See [RESULTS.md](RESULTS.md). Headlines:

```text
video, 4 clips             66.2% of units match exactly
video, 5 clips + audio     59.5% (audio units are harder)
synthetic rotation         noise ±2 drops exact matching from 76% to 23%
prediction                 unit-level 66.5% vs 17.5% (identity baseline)
candidate sets             95.0% hit, mean set size 1.23
context width              byte accuracy 85.8% → 94.2% as neighbours are added
```

## What is not here

```text
no hardware, no camera, no microphone, no sensors
no learning of the encoder
no baselines against other architectures
no claim that any of this is cognition
```

## Reading order

1. `INTRO.en.md` — what the design is trying to do
2. `Body/v3b.py` — the core, top to bottom
3. `RESULTS.md` — what the experiments showed, including what failed
4. `run_sets2.py` — the smallest script that shows the approximate layer

## License

AGPL-3.0-or-later. See `LICENSE`.
