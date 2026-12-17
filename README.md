# Cross-Campaign Coordination Structure in State-Sponsored Information Operations

Network analysis of three state-linked information operations from the (now discontinued)
X/Twitter Information Operations archive. We build two graphs per campaign and compare their
structure across campaigns operating at very different scales.

**CS 6140 Data Mining, Fall 2026, University of Utah.**
Sumaiya Azad (u1494915), Tasnim Rahman (u1529473).

---

## Deliverables

- **Final report:** [`report/Final_Report.pdf`](report/Final_Report.pdf)
- **Poster:** [`poster/poster.pdf`](poster/poster.pdf) (36 x 24 in; editable source in [`poster/poster.pptx`](poster/poster.pptx))
- Earlier reports: [`report/Data_Collection.pdf`](report/Data_Collection.pdf), [`report/Intermediate_Report.pdf`](report/Intermediate_Report.pdf)

[![Poster preview](poster/poster.png)](poster/poster.pdf)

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
pip install pandas numpy scipy networkx scikit-learn matplotlib
```

Tested with Python 3.12 and networkx 3.7.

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

### 4. Bipartite null for the AT graphs

```bash
python bipartite_null.py out/ 500
```

**Runtime: ~35 min**, almost entirely Cuba.

Do campaign accounts share the same outside targets more than chance? Pairwise Jaccard overlap
between agents' target sets is summarised (mean, share of pairs with any common target, 95th
percentile, modularity of Louvain groups on the overlap-weighted agent graph) and compared with 500
random bipartite graphs that keep **both** degree sequences: every agent contacts the same number of
targets and every target is contacted by the same number of agents. Sampling uses the Curveball
algorithm (Strona et al. 2014) with a burn-in of 20 trades per agent and 5 trades per agent between
draws; both degree sequences are asserted unchanged on every run. Writes `bipartite_null_table.csv` and
`bipartite_null.png`. Shared helpers live in `at_common.py`.

### 5. Target overlap and its agreement with the AA communities

```bash
python at_jaccard.py out/
```

**Runtime: seconds.**

Pairwise Jaccard overlap for every pair of agents, Louvain groups on the overlap-weighted agent
graph, and a comparison of those groups with the AA Louvain communities on agents present in both
graphs (adjusted mutual information and adjusted Rand index, with a 2,000-shuffle permutation p).
Writes `at_jaccard_table.csv`, `at_overlap_groups_<campaign>.csv` and `at_jaccard.png`.

### 6. Hub and bridge roles

```bash
python hubs_bridges.py out/
```

**Runtime: seconds.**

Guimerà–Amaral roles on each AA graph: within-community degree z and participation coefficient P
(unweighted; weighted variants written alongside), seven role classes, and Spearman correlations
between internal position (degree, z, P) and outward reach (distinct outside targets in the AT
graph). Recomputes the Louvain partition with the shared seed and checks it against
`communities_<campaign>.csv`. Writes `roles_<campaign>.csv`, `roles_table.csv` and `roles.png`.

### 7. Seed stability

```bash
python stability.py out/ 30
```

**Runtime: ~90 s.** Louvain across 30 seeds on each AA graph and each overlap graph: spread of Q,
range of community counts, pairwise ARI between partitions. Writes `stability_table.csv`.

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

Target overlap against the bipartite null, 500 draws, both degree sequences fixed.

| | armenia | ghana | cuba |
|---|---|---|---|
| mean pairwise Jaccard, obs / null | 0.022 / 0.013, z = +8.0 | 0.010 / 0.006, z = +24.6 | 0.085 / 0.080, z = +38.7 |
| share of pairs with a common target | 0.345 / 0.353, z = -0.4 `ns` | 0.530 / 0.499, z = +1.9 `ns` | 0.873 / 0.951, z = -16.2 |
| 95th percentile Jaccard | 0.104 / 0.062, z = +7.2 | 0.032 / 0.023, z = +14.9 | 0.236 / 0.180, z = +243.1 |
| Q of overlap groups | 0.370 / 0.245, z = +3.2 | 0.400 / 0.119, z = +16.3 | 0.133 / 0.124, z = +13.0 |

Cuba's z-scores are large because the null barely varies at that size; the observed–null gaps are small. What changes in Cuba is the shape: the typical pair shares less than chance, the top pairs share more.

Target overlap and the AA communities (`at_jaccard_table.csv`):

| | armenia | ghana | cuba |
|---|---|---|---|
| mean pairwise Jaccard | 0.022 | 0.010 | 0.085 |
| share of agent pairs with a common target | 0.34 | 0.53 | 0.87 |
| overlap groups / Q | 5 / 0.370 | 6 / 0.400 | 4 / 0.133 |
| ARI, AA communities vs overlap groups (perm. p) | 0.15 (0.04) | 0.20 (< 0.001) | 0.004 (0.10) |

Hub and bridge roles (`roles_table.csv`):

| | armenia | ghana | cuba |
|---|---|---|---|
| accounts / communities | 22 / 3 | 54 / 8 | 442 / 9 |
| hubs (z ≥ 2.5) | 0 | 1 | 0 |
| accounts with P = 0 (all links inside own community) | 36% | 46% | 3% |
| accounts with P ≥ 0.62 (connector or kinless) | 0% | 25% | 86% |
| Spearman ρ, AA degree vs outside targets reached | −0.17 `ns` | +0.79 | +0.84 |

In Ghana and Cuba the accounts with the most internal links also reach the most outsiders. In
Armenia they are different accounts: the three biggest reachers (294, 89 and 46 targets) each have
two internal links and P = 0.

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
├── at_common.py            # AT loading, Jaccard, Curveball sampler
├── bipartite_null.py       # bipartite (both-degree-preserving) null for the AT graphs
├── at_jaccard.py           # target overlap, overlap groups, agreement with AA communities
├── hubs_bridges.py         # Guimerà–Amaral roles + internal position vs outward reach
├── stability.py            # Louvain across seeds
├── report/                 # Final_Report.pdf, Data_Collection.pdf, Intermediate_Report.pdf
├── poster/                 # poster.pdf, poster.pptx, poster.png (preview)
├── dataset/                # raw CSVs (gitignored, not distributed)
├── out/                    # edge lists, result tables, figures
└── README.md
```

---

## Future work

- Degree-corrected stochastic block model as an alternative to Louvain, which has a known
  resolution limit on small graphs. Dropped from the final report: a second community method would
  have added a second set of partitions to reconcile rather than a new finding.
- Synthetic campaigns sampled from a fitted model, to test how the statistics scale with size.
  Dropped: three real campaigns are not enough to calibrate such a model.
- A matched organic baseline, so that "different from random" can become "different from normal".

---

## Data provenance and use

The X/Twitter Information Operations archive was a public release by the platform, obtained before
the archive was discontinued. No data-use agreement applies. Account identifiers are the platform's
own hashes; no deanonymisation is attempted and no raw tweet text, URLs or geocoordinates are
retained in the derived data. Attribution of these accounts to state-linked campaigns is the
platform's, not ours.
