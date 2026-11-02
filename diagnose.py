#!/usr/bin/env python3
"""
Step 3b: two fixes / checks on the modularity result.

(1) Two-sided p-value. communities.py computed a ONE-SIDED p (fraction of null
    >= observed), which is meaningless when observed is BELOW the null, as for
    armenia. This reports both tails.

(2) Decompose the effect. The main null rewires topology AND reshuffles weights
    at once, so a significant z could come from either. This runs a cheap
    weights-only null (topology untouched, weights permuted) to separate them.
    Fast even on cuba, because no rewiring is involved.

Usage: python diagnose.py out/ [n_iter]
"""
import sys, os, glob
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities, modularity

ORDER = ['armenia', 'ghana', 'cuba']
SEED = 20261101


def undirected(path):
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst']); df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(agg, 'a', 'b', edge_attr='weight')


def Q_of(G, seed, weight='weight'):
    return modularity(G, louvain_communities(G, weight=weight, seed=seed), weight=weight)


def main(outdir, n_iter=500):
    rng = np.random.default_rng(SEED)
    rows = {}
    for camp in ORDER:
        hits = glob.glob(os.path.join(outdir, f'*{camp}*_AA.csv.gz'))
        if not hits: continue
        G = undirected(hits[0])
        w = [d['weight'] for _, _, d in G.edges(data=True)]

        Q_w = Q_of(G, SEED)                      # weighted, observed
        Q_u = Q_of(G, SEED, weight=None)         # unweighted, observed

        # weights-only null: same topology, weights permuted
        nq = []
        for _ in range(n_iter):
            H = G.copy()
            for (u, v), ww in zip(H.edges(), rng.permutation(w)):
                H[u][v]['weight'] = float(ww)
            nq.append(Q_of(H, int(rng.integers(1e9))))
        nq = np.array(nq)
        z = (Q_w - nq.mean()) / nq.std(ddof=1)
        p_hi = (1 + (nq >= Q_w).sum()) / (1 + len(nq))
        p_lo = (1 + (nq <= Q_w).sum()) / (1 + len(nq))

        rows[camp] = {
            'Q_weighted_obs': Q_w,
            'Q_unweighted_obs': Q_u,
            'weightnull_mean': nq.mean(),
            'weightnull_sd': nq.std(ddof=1),
            'z_weights_only': z,
            'p_two_sided': min(1.0, 2 * min(p_hi, p_lo)),
        }
        print(f'  {camp:9s} done')

    tab = pd.DataFrame(rows)
    pd.set_option('display.width', 130, 'display.float_format', '{:.4f}'.format)
    print('\n====== WEIGHTS-ONLY NULL (topology fixed) + unweighted cross-check ======')
    print(tab.to_string())
    tab.to_csv(os.path.join(outdir, 'diagnostic_table.csv'))

    print('\nTwo-sided p for the MAIN (full) null, from communities.py numbers:')
    main_z = {'armenia': -5.4917, 'ghana': 0.7875, 'cuba': 9.8527}
    from math import erfc, sqrt
    for c, zz in main_z.items():
        print(f'  {c:9s} z={zz:+7.3f}   two-sided p ~ {erfc(abs(zz)/sqrt(2)):.2e}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out',
         int(sys.argv[2]) if len(sys.argv) > 2 else 500)
