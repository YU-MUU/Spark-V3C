# V3C — introduction

**Software** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24746215.svg)](https://doi.org/10.5281/zenodo.24746215)
**Paper** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24746451.svg)](https://doi.org/10.5281/zenodo.24746451)

## The one-sentence version

Recognition is one operation — compare stored bytes for exact equality — and
everything else is a record of what that comparison did.

## Why such a severe restriction

Most recognition systems begin by deciding what counts as "the same". That
decision usually hides a metric, a threshold, or a learned representation.
V3C removes it: two units are the same if their bytes are identical, and
otherwise they are not.

The interesting question is then not "how well does it recognise", but
**how far can structure grow from that single primitive**.

## The primitives

```text
Ard           all raw data live here, one place: zone, internal time, bytes
exact match   same zone, byte-for-byte equality
index         the only output of a match; data is never moved
gap           a failed comparison, recorded as an affirmative claim
              that the data are insufficient
negation      the old claim moves to the negative side; the reason stays
reward        two events only: a gap opens (−1), a gap closes (+2)
```

## What grows on top

```text
C group     already-indexed records that are most similar to one another
W whole     a C group with at least two members, taken as a single thing
D zone      direction: an angle attached to every unit of a frame
M zone      the agent's own motion state, one record per tick
prediction  for each byte, the set of values that followed this context
```

The approximate layer is deliberately separate: `approx_same` is used for
prediction and module agreement, never for judgment. A prediction that fails
is recorded as a **mistake of understanding** — it does not undo the
recognition that was already made.

## What the experiments show

```text
exact matching is fragile      noise of ±2 grey levels: 76% → 23%
prediction is a set           95.0% hit, mean set size 1.23
context is what carries it    one neighbour: 85.8% → 88.5%
composition decays slowly     94.8% → 91.7% → 89.3% over three steps
the model knows its gaps      turning: coverage 66%, hit 91%
```

The last line matters most: the system is more often silent than wrong.

## What it is not

```text
not a robot, not a product, not a claim about cognition
no hardware has ever been attached
no comparison against other architectures
```

## Reading order

1. `README.md`
2. `Body/v3b.py` — the core
3. `RESULTS.md` — every number, including the failed attempts
4. `run_sets2.py` — the approximate layer, in isolation

## License

AGPL-3.0-or-later.
