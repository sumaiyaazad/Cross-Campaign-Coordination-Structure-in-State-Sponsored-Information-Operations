#!/usr/bin/env python3
"""
Step 3c: is there any community structure in the TOPOLOGY alone?

Observed : unweighted Louvain on the undirected AA graph -> Q_obs
Null     : degree-preserving rewiring (double edge swap), unweighted Louvain.
           No weights anywhere, so this isolates the topology effect.

Usage: python unweighted_null.py out/ [n_iter]      (default 200)
Writes: out/unweighted_null_table.csv, out/unweighted_null.png
"""
import sys, os, glob, time
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['armenia', 'ghana', 'cuba']
SEED = 20261101
SWAP_MULT = 3


def undirected(path):
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst']); df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(agg, 'a', 'b')          # no weight attribute


def Q_u(G, seed):
    return modularity(G, louvain_communities(G, weight=None, seed=seed), weight=None)


def main(outdir, n_iter=200):
    rng = np.random.default_rng(SEED)
    rows, nulls = {}, {}
    for camp in ORDER:
        hits = glob.glob(os.path.join(outdir, f'*{camp}*_AA.csv.gz'))
        if not hits:
            print(f'  [skip] {camp}'); continue
        G = undirected(hits[0]); E = G.number_of_edges()
        Q_obs = Q_u(G, SEED)

        t0 = time.time(); nq = []
        for _ in range(n_iter):
            H = G.copy()
            try:
                nx.double_edge_swap(H, nswap=SWAP_MULT * E, max_tries=SWAP_MULT * E * 20,
                                    seed=int(rng.integers(1e9)))
            except nx.NetworkXAlgorithmError:
                pass
            nq.append(Q_u(H, int(rng.integers(1e9))))
        nq = np.array(nq); secs = time.time() - t0

        z = (Q_obs - nq.mean()) / nq.std(ddof=1)
        p_hi = (1 + (nq >= Q_obs).sum()) / (1 + len(nq))
        p_lo = (1 + (nq <= Q_obs).sum()) / (1 + len(nq))
        p2 = min(1.0, 2 * min(p_hi, p_lo))
        floor = 2 / (len(nq) + 1)

        rows[camp] = {'nodes': G.number_of_nodes(), 'edges': E,
                      'density': 2 * E / (G.number_of_nodes() * (G.number_of_nodes() - 1)),
                      'Q_obs_unweighted': Q_obs, 'null_mean': nq.mean(),
                      'null_sd': nq.std(ddof=1), 'z_score': z,
                      'p_two_sided': p2, 'p_floor': floor,
                      'runs': len(nq), 'secs': round(secs, 1)}
        nulls[camp] = (nq, Q_obs)
        print(f'  {camp:9s} Q={Q_obs:.4f}  z={z:+.2f}  ({secs:.0f}s)')

    tab = pd.DataFrame(rows)
    pd.set_option('display.width', 130, 'display.float_format', '{:.4f}'.format)
    print('\n========= TOPOLOGY-ONLY: unweighted Q vs degree-preserving null =========')
    print(tab.to_string())
    print('\nnote: p_two_sided cannot go below p_floor with this many runs;')
    print('      report it as "p < floor" rather than as an exact value.')
    tab.to_csv(os.path.join(outdir, 'unweighted_null_table.csv'))

    if nulls:
        fig, ax = plt.subplots(1, len(nulls), figsize=(4.2 * len(nulls), 3.2), squeeze=False)
        for j, (camp, (nq, qo)) in enumerate(nulls.items()):
            a = ax[0][j]
            a.hist(nq, bins=30, color='#9fb3c8', edgecolor='white')
            a.axvline(qo, color='#c2571a', lw=2)
            a.set(title=f'{camp} unweighted (Q={qo:.3f})', xlabel='modularity Q',
                  ylabel='null runs' if j == 0 else '')
            a.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(os.path.join(outdir, 'unweighted_null.png'), dpi=160)
        print(f'\nwrote {outdir}/unweighted_null_table.csv and unweighted_null.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out',
         int(sys.argv[2]) if len(sys.argv) > 2 else 200)
