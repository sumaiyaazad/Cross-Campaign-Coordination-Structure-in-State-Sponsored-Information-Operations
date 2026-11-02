# Cross-Campaign Structure in State-Linked Influence Operations

Network analysis of three state-linked information operations from the (now discontinued)
X/Twitter Information Operations archive. We build two graphs per campaign and compare their
structure across campaigns operating at very different scales.

**CS 6140 Data Mining, Fall 2026, University of Utah.**
Sumaiya Azad (u1494915), Tasnim Rahman (u1529473).

---

## The two graphs

| | edges | type | measures |
|---|---|---|---|
| **AA** (agent–agent) | retweets and mentions *among* attributed accounts | directed, weighted, simple | internal coordination |
| **AT** (agent–target) | attributed accounts to outside users | directed, weighted, **bipartite** | outward reach |

An edge runs from the acting account to the one it retweeted or mentioned, weighted by the number
of interactions. Retweet and mention events for the same ordered pair are **merged into one edge**,
with the breakdown kept in separate `w_rt` / `w_mention` columns so it never enters a graph
computation. Self-loops are dropped.

---

## Data

Three campaigns: `armenia_feb2021`, `ghana_mar2020`, `cuba_oct2020`. 4.92M tweets across 594
attributed accounts, September 2010 to November 2020. One tweet-level CSV per campaign, 3.2 GB in
total.

**The raw CSVs are not in this repository.** `dataset/` is gitignored, since a single campaign file
exceeds GitHub's 100 MB limit. Place the CSVs in `dataset/` yourself:

```
dataset/
├── armenia_feb2021.csv
├── ghana_mar2020.csv
└── cuba_oct2020.csv
```

Account identifiers are the platform's own base64 hashes, consistent within a campaign, so accounts
are pseudonymous but distinguishable. The derived edge lists in `out/` are committed, so every
analysis step after `build_edges.py` reproduces without the raw archive.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # or use conda
pip install pandas numpy networkx matplotlib
```

Tested with Python 3.11 and networkx 3.6.

---

## Running the pipeline

Run in order. Every script writes into `out/`.

### 1. Build the edge lists

```bash
for f in dataset/*.csv; do python build_edges.py "$f" out/; done
```

Reads only the four columns it needs, in 200k-row chunks, so Cuba's 4.8M rows stay within memory.
**Runtime: ~3 min (cuba), seconds for the others.**

Writes `out/<campaign>_AA.csv.gz` and `out/<campaign>_AT.csv.gz` with columns
`src, dst, weight, w_rt, w_mention`.

Each run prints an integrity check. `self-loops dropped` must be ≥ 0, and
`interaction events − edge weight retained` must equal the self-loop count. Ghana:
5,791 + 38,892 − 4,000 = 40,683.

### 2. Structural metrics and degree distributions

```bash
python structure.py out/
```

**Runtime: seconds.** Writes `structure_table.csv` and `degree_dist.png`.

Agent–agent: density, reciprocity, clustering, weakly connected components, degree and weight Gini,
share of edge weight from retweets. Agent–target: density, mean targets per agent, out/in-degree
Gini, share of targets contacted only once.

### 3. Communities and the full null

```bash
python communities.py out/ 500
```

**Runtime: ~31 min**, almost entirely Cuba. Use `200` for a faster first look.

Louvain on the weighted undirected projection of each AA graph gives observed modularity *Q*. The
null rewires edges preserving every node's exact degree (double edge swap) *and* reshuffles the
weights, 500 times. Writes `community_table.csv`, `communities_<campaign>.csv` (node → community),
and `null_modularity.png`.

### 3b. Two-sided p-values and the weights-only null

```bash
python diagnose.py out/ 500
```

**Runtime: seconds** (no rewiring).

Two fixes. The p-value in step 3 counts `null >= observed`, which is one-sided and misreports any
campaign whose *Q* falls *below* its null. And the step-3 null changes topology and weights at once,
so a significant z cannot be attributed to either. This freezes the topology and permutes weights
only, and reports unweighted *Q* as a cross-check. Writes `diagnostic_table.csv`.

### 3c. Topology-only null

```bash
python unweighted_null.py out/ 500
```

**Runtime: ~32 min**, almost entirely Cuba.

The opposite isolation: weights discarded entirely, unweighted Louvain against an unweighted
degree-preserving null. Writes `unweighted_null_table.csv` and `unweighted_null.png`.

---

## Results

Modularity against three nulls, 500 permutations each. `ns` = not significant.

| | full null (rewire + weights) | weights only | topology only |
|---|---|---|---|
| **armenia** | Q 0.098 / 0.247, z = −5.49 | z = −5.18 | Q 0.196 / 0.190, z = +0.36 `ns` |
| **ghana** | Q 0.678 / 0.640, z = +0.79 `ns` | z = +0.76 `ns` | Q 0.426 / 0.309, z = +9.30 |
| **cuba** | Q 0.362 / 0.332, z = +9.85 | z = +9.71 | Q 0.103 / 0.045, z = +25.16 |

Each null answers a different question: whether the graph as a whole is more clustered than chance,
whether the signal lies in *how much* pairs interact, and whether it lies in *who* connects to whom.

### Reading the numbers

- **A large z is not a large effect.** Cuba's topology z = +25 comes from a *Q* gap of 0.058 against
  a null standard deviation of 0.0023. Report the raw gap alongside every z.
- **With 500 permutations the smallest two-sided p is 0.004.** Report `p < 0.004 (500 permutations)`,
  never an exact value at the floor.
- **Density bounds *Q*.** Cuba's AA graph is 29% dense so *Q* cannot get high; Ghana at 9.8% reaches
  a high *Q* almost for free. Absolute *Q* is not comparable across campaigns, which is the reason
  for the nulls.
- **Armenia's AA graph is small** (22 nodes, 53 undirected edges). Results there are fragile in
  either direction.

### Reproducibility

Louvain is stochastic: it processes nodes in random order, so partitions vary between runs. All
scripts seed with `SEED = 20261101`. Changing the seed changes *Q* slightly; the z-scores are stable
because the null is regenerated under the same seed stream.

---

## Repository layout

```
.
├── build_edges.py          # raw CSV -> AA and AT edge lists
├── structure.py            # structural metrics + degree distributions
├── communities.py          # Louvain + full null
├── diagnose.py             # two-sided p + weights-only null
├── unweighted_null.py      # topology-only null
├── dataset/                # raw CSVs (gitignored, not distributed)
├── out/                    # edge lists, result tables, figures
└── README.md
```

---

## Planned

- Hub and bridge roles: within-module degree z-score and participation coefficient.
- Agent–target overlap: pairwise Jaccard between agents' target sets.
- Degree-corrected stochastic block model as an alternative to Louvain, which has a known
  resolution limit on small graphs.
- A bipartite null for the AT graphs, preserving both degree sequences.

---

## Data provenance and use

The X/Twitter Information Operations archive was a public release by the platform, obtained before
the archive was discontinued. No data-use agreement applies. Account identifiers are the platform's
own hashes; no deanonymisation is attempted and no raw tweet text, URLs or geocoordinates are
retained in the derived data. Attribution of these accounts to state-linked campaigns is the
platform's, not ours.
