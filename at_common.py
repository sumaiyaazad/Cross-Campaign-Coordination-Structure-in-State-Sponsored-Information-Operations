#!/usr/bin/env python3
"""
Shared helpers for the agent-target (AT) analyses: loading the bipartite
edge list, pairwise Jaccard overlap between agents' target sets, summary
statistics, and the Curveball algorithm for a bipartite null that keeps
every agent's out-degree and every target's in-degree fixed.
"""
import glob, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity

ORDER = ['armenia', 'ghana', 'cuba']
SEED = 20261101
COLORS = {'armenia': '#1b6ca8', 'ghana': '#c2571a', 'cuba': '#2e7d4f'}


def find(outdir, camp, kind):
    hits = glob.glob(os.path.join(outdir, f'*{camp}*_{kind}.csv.gz'))
    return hits[0] if hits else None


def load_at(path):
    """AT edge list -> (agent ids, target ids, binary agent x target CSR, df)."""
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    agents = np.array(sorted(df['src'].unique()))
    targets = np.array(sorted(df['dst'].unique()))
    ai = pd.Series(np.arange(len(agents)), index=agents)
    ti = pd.Series(np.arange(len(targets)), index=targets)
    A = sp.csr_matrix((np.ones(len(df)), (ai[df['src']].values, ti[df['dst']].values)),
                      shape=(len(agents), len(targets)))
    A.data[:] = 1.0                       # binary: one entry per (agent, target)
    return agents, targets, A, df


def rows_from_csr(A):
    """One Python set of target indices per agent row."""
    return [set(A.indices[A.indptr[i]:A.indptr[i + 1]].tolist()) for i in range(A.shape[0])]


def csr_from_rows(rows, n_targets):
    indptr = np.zeros(len(rows) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(r) for r in rows])
    indices = np.fromiter((t for r in rows for t in r), dtype=np.int64, count=indptr[-1])
    return sp.csr_matrix((np.ones(indptr[-1]), indices, indptr), shape=(len(rows), n_targets))


def jaccard(A):
    """Pairwise Jaccard between rows of binary CSR A. Returns dense n x n (diag = 0)."""
    deg = np.asarray(A.sum(1)).ravel()
    inter = (A @ A.T).toarray()
    union = deg[:, None] + deg[None, :] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        J = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(J, 0.0)
    return J


def projection(J, agents=None):
    """Weighted undirected graph on agents; edge weight = Jaccard, zero pairs omitted."""
    G = nx.from_numpy_array(J)            # nodes 0..n-1, weight attr from matrix
    if agents is not None:
        G = nx.relabel_nodes(G, dict(enumerate(agents)))
    return G


def louvain_Q(G, seed):
    parts = louvain_communities(G, weight='weight', seed=seed)
    return modularity(G, parts, weight='weight'), parts


def summary(J, seed):
    """Statistics of one agent x agent Jaccard matrix."""
    n = J.shape[0]
    iu = np.triu_indices(n, 1)
    v = J[iu]
    Q, parts = louvain_Q(projection(J), seed)
    return {
        'mean_jaccard': float(v.mean()),
        'median_jaccard': float(np.median(v)),
        'frac_pairs_sharing': float((v > 0).mean()),
        'p95_jaccard': float(np.percentile(v, 95)),
        'frac_pairs_ge_0.5': float((v >= 0.5).mean()),
        'Q_projection': float(Q),
        'n_groups': len(parts),
    }, v, parts


def curveball(rows, n_trades, rng):
    """
    Curveball (Strona et al. 2014): repeatedly pick two agents and randomly
    re-deal the targets that only one of them has. Row sums (agent out-degree)
    and column sums (target in-degree) are preserved exactly. Modifies rows.
    """
    n = len(rows)
    pairs = rng.integers(0, n, size=(n_trades, 2))
    for i, j in pairs:
        if i == j:
            continue
        Si, Sj = rows[i], rows[j]
        shared = Si & Sj
        oi = Si - shared
        oj = Sj - shared
        if not oi or not oj:
            continue
        pool = list(oi) + list(oj)
        rng.shuffle(pool)
        k = len(oi)
        rows[i] = shared | set(pool[:k])
        rows[j] = shared | set(pool[k:])
    return rows
