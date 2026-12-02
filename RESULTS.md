# Results

Every number below is produced by a script in this repository. Nothing is
hand-tuned; the scripts are deterministic (fixed seeds, no external data).

## 1. Video corpus (exact matching)

Four short videos, 5 fps, 16×12 frames, 16 cells.

```text
frames            383
units             6128
matched           4055   (66.2%)
gaps              2073
Ard records       12467
indexes            8940
size              2.87 MB
determinism       two runs produce identical bytes
```

Script: `zhixie/ingest.py` (not shipped here — it needs the video files).

## 2. Five clips from Pixabay (no audio track)

```text
frames   610    units 9760    matched 7676 (78.6%)    gaps 2084
size     466 KB    cross-zone links 0 (no audio stream)
```

Per clip:

| clip | frames | matched | gaps | rate |
|---|---|---|---|---|
| cornfield | 139 | 2138 | 86 | 96.1% |
| ocean spray | 150 | 1863 | 537 | 77.6% |
| ocean rocks | 127 | 1724 | 308 | 84.8% |
| waterfall | 111 | 1698 | 78 | 95.6% |
| horses | 83 | 253 | 1075 | 19.1% |

Natural, slow scenes match well. Moving animals do not: they produce 12.95
new unit patterns per frame against 0.60 for a static cornfield.

## 3. Synthetic rotation

A procedurally generated panorama, four texture segments, camera rotating
0–355° at 5° per frame, two passes.

| noise (grey levels) | pass 1 | pass 2 | distinct modes | multi-angle units | C groups |
|---|---|---|---|---|---|
| ±0 | 75.8% | 100.0% | 252 | 74 | 66 |
| ±1 | 46.4% | 63.1% | 1024 | 215 | 228 |
| ±2 | 23.1% | 35.0% | 1629 | 155 | 165 |
| ±3 | 15.6% | 21.4% | 1875 | 94 | 98 |
| ±4 | 11.5% | 15.2% | 1994 | 60 | 64 |

Script: `bench_angle.py`.

**Two things to note.** Pass 2 at noise 0 is 100% because it replays pass 1
exactly — recognition of a memorised loop, not generalisation. And ±2 grey
levels (0.8% of full scale) is enough to move matching from 76% to 23%,
because the encoder quantises gradients into a handful of direction codes and
noise flips codes near zero.

## 4. Simulated 3D world

`sim3d.py`: a 12×3×12 room, checkerboard floor, four spheres, ray-traced at
4× supersampling then downsampled to 16×12. The body has two degrees of
freedom (yaw rate, forward speed); its motion state is written to the M zone
each tick, the camera angle to the D zone.

```text
40 frames, 625 indexed units
C groups 22, W wholes 22, cluster sizes 2…143
```

## 5. Prediction

Unit-level prediction from a table of (position, byte, motion bucket) →
next byte. Test: 120 frames, phases still / turn / still / turn.

| | bytes correct | whole units correct |
|---|---|---|
| model, still | 95.8% | 95.0% |
| identity, still | 99.8% | 98.5% |
| model, turning | 88.8% | 66.5% |
| identity, turning | 76.4% | 17.5% |

Script: `run_unit_predict.py`. Byte-level prediction is what keeps whole
units alive while turning: one wrong byte ruins an exact match.

## 6. Context width

| key | coverage | accuracy within coverage | identity |
|---|---|---|---|
| (pos, byte, bucket) | 94.8% | 85.8% | 85.8% |
| + left | 93.1% | 88.5% | 85.8% |
| + left, right | 88.6% | 91.0% | 85.8% |
| + up (cell above) | 82.7% | 92.9% | 85.8% |
| + up, down | 77.0% | 94.2% | 85.8% |

Script: `run_context2.py`. Each neighbour buys ~1.5 points of accuracy and
costs ~5 points of coverage.

## 7. Composition

Same table applied repeatedly, key = (pos, byte, left, right, up, bucket).

| steps | coverage | accuracy within coverage | identity |
|---|---|---|---|
| 1 | 65.3% | 94.8% | 85.8% |
| 2 | 73.5% | 91.7% | 80.2% |
| 3 | 75.2% | 89.3% | 78.0% |

Decay is 2–3 points per step. Three-step accuracy (89.3%) is still above
one-step identity (85.8%).

## 8. Candidate sets

Prediction outputs, for each byte, the set of values that followed this
context. A hit means the observed byte is in the set.

```text
coverage 78.0%   mean set size 1.23   hit 95.0%
single-value prediction 80.3%   identity 85.8%
```

Split by phase:

```text
still  coverage 97.2%  mean 1.01  p90 1  max 3  hit 99.0%
turn   coverage 66.1%  mean 1.45  p90 2  max 5  hit 90.9%
```

Scripts: `run_sets.py`, `run_sets2.py`.

Single-value prediction is **worse than doing nothing** (80.3% vs 85.8%):
the context is informative but not decisive. Only a set can beat identity.
The set stays small — 69% of bytes have exactly one candidate even while
turning — so the 95% is not bought by admitting everything.

## 9. Prediction errors and gaps

With prediction wired into `judge_frame` (120 frames):

```text
predictions          113
hit rate             95.0%
prediction errors    531 events
recognition gaps     739
frames with errors   avg gaps 10.1
frames without       avg gaps  1.2
```

Two measurements of the same thing from different sides: where prediction
fails, exact recognition also fails, eight times more often.

A prediction error is recorded and does **not** undo the recognition.

## 10. What failed

```text
displacement model    best cell shift is (0,0) for every motion bucket:
                      this encoder transforms direction codes, it does not
                      slide content, so "modules move" is the wrong picture
pairwise C groups     625 units → 23,705 groups; clusters chain and their
                      intersection is always empty
W as intersection      no data supports it; W is the group itself
tie-break by minimum  59.6% byte accuracy, far below identity
motion-bucket analogy no gain: shapes do not recur at neighbouring buckets
```
