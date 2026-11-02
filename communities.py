#!/usr/bin/env python3
"""
Step 3: community structure in each agent-agent graph, tested against a
degree-preserving configuration-model null.

Observed : Louvain on the weighted undirected projection -> modularity Q_obs
Null     : rewire edges preserving every node's degree (double edge swap),
           reshuffle the weights, rerun Louvain. Repeat n_iter times.
Report   : Q_obs, the null mean/sd, a z-score, and an empirical p-value.

Usage: python communities.py out/ [n_iter]
Writes: out/communities_<campaign>.csv  (node -> community)
        out/null_modularity.png
"""
import sys, os, glob, time
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['armenia', 'ghana', 'cuba']
SEED  = 20261101


def undirected(path):
    """Directed AA edge list -> weighted undirected simple graph (weights summed)."""
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst'])
    df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(agg, 'a', 'b', edge_attr='weight')


def louvain_Q(G, seed):
    parts = louvain_communities(G, weight='weight', seed=seed)
    return modularity(G, parts, weight='weight'), parts


def null_Q(G, n_iter, swap_mult, rng):
    """Degree-preserving rewiring + weight reshuffle, then Louvain."""
    weights = [d['weight'] for _, _, d in G.edges(data=True)]
    E = G.number_of_edges()
    out = []
    for i in range(n_iter):
        H = G.copy()
        try:
            nx.double_edge_swap(H, nswap=swap_mult * E,
                                max_tries=swap_mult * E * 20, seed=int(rng.integers(1e9)))
        except nx.NetworkXAlgorithmError:
            pass                       # too few edges to swap; leave as is
        perm = rng.permutation(weights)
        for (u, v), w in zip(H.edges(), perm):
            H[u][v]['weight'] = float(w)
        out.append(louvain_Q(H, int(rng.integers(1e9)))[0])
    return np.array(out)


def main(outdir, n_iter=500, swap_mult=3):
    rng = np.random.default_rng(SEED)
    rows, nulls = {}, {}

    for camp in ORDER:
        hits = glob.glob(os.path.join(outdir, f'*{camp}*_AA.csv.gz'))
        if not hits:
            print(f'  [skip] {camp}');  continue
        G = undirected(hits[0])
        Q_obs, parts = louvain_Q(G, SEED)
        sizes = sorted((len(p) for p in parts), reverse=True)

        t0 = time.time()
        nq = null_Q(G, n_iter, swap_mult, rng)
        secs = time.time() - t0

        z = (Q_obs - nq.mean()) / nq.std(ddof=1)
        p = (1 + (nq >= Q_obs).sum()) / (1 + len(nq))     # conservative empirical p
        rows[camp] = {
            'nodes': G.number_of_nodes(), 'undirected_edges': G.number_of_edges(),
            'Q_observed': Q_obs, 'n_communities': len(parts),
            'community_sizes': str(sizes[:6]) + ('...' if len(sizes) > 6 else ''),
            'Q_null_mean': nq.mean(), 'Q_null_sd': nq.std(ddof=1),
            'z_score': z, 'p_empirical': p, 'null_runs': len(nq),
            'null_secs': round(secs, 1),
        }
        nulls[camp] = (nq, Q_obs)

        memb = {n: i for i, p_ in enumerate(parts) for n in p_}
        pd.Series(memb, name='community').rename_axis('node') \
          .to_csv(os.path.join(outdir, f'communities_{camp}.csv'))
        print(f'  {camp:9s} Q={Q_obs:.4f}  z={z:+.2f}  ({secs:.1f}s for {n_iter} null runs)')

    tab = pd.DataFrame(rows)
    pd.set_option('display.width', 130, 'display.float_format', '{:.4f}'.format)
    print('\n================ COMMUNITY STRUCTURE vs CONFIGURATION-MODEL NULL ===============')
    print(tab.to_string())
    tab.to_csv(os.path.join(outdir, 'community_table.csv'))

    if nulls:
        fig, ax = plt.subplots(1, len(nulls), figsize=(4.2 * len(nulls), 3.2), squeeze=False)
        for j, (camp, (nq, qo)) in enumerate(nulls.items()):
            a = ax[0][j]
            a.hist(nq, bins=30, color='#9fb3c8', edgecolor='white')
            a.axvline(qo, color='#c2571a', lw=2)
            a.set(title=f'{camp}  (Q={qo:.3f})', xlabel='modularity Q',
                  ylabel='null runs' if j == 0 else '')
            a.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, 'null_modularity.png'), dpi=160)
        print(f'\nwrote {outdir}/community_table.csv, communities_*.csv, null_modularity.png')


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'out'
    it  = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    main(out, it)
