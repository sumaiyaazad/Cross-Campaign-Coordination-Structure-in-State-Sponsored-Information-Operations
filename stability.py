#!/usr/bin/env python3
"""
Step 7: how much do the Louvain results depend on the random seed?

Re-runs Louvain with 30 seeds on each weighted AA graph and on each
overlap-weighted agent graph (from the AT Jaccard matrix). Reports the spread
of Q, the range of community counts, and the mean pairwise adjusted Rand
index (ARI) between partitions (1 = identical, 0 = chance agreement).

Usage : python stability.py out/ [n_seeds]       (default 30)
Writes: out/stability_table.csv
"""
import sys, os, itertools
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import adjusted_rand_score
from at_common import ORDER, SEED, find, load_at, jaccard, projection


def undirected(path):
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst']); df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(agg, 'a', 'b', edge_attr='weight')


def run(G, seeds):
    nodes = list(G.nodes()); Qs, labs, ks = [], [], []
    for s in seeds:
        parts = louvain_communities(G, weight='weight', seed=int(s))
        Qs.append(modularity(G, parts, weight='weight')); ks.append(len(parts))
        m = {n: i for i, p in enumerate(parts) for n in p}
        labs.append([m[n] for n in nodes])
    aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(labs, 2)]
    return {'Q_mean': np.mean(Qs), 'Q_sd': np.std(Qs, ddof=1), 'Q_min': min(Qs), 'Q_max': max(Qs),
            'communities_min': min(ks), 'communities_max': max(ks),
            'ARI_mean': np.mean(aris), 'ARI_min': min(aris), 'seeds': len(seeds)}


def main(outdir, n_seeds=30):
    rng = np.random.default_rng(SEED); seeds = rng.integers(1e9, size=n_seeds)
    rows = {}
    for camp in ORDER:
        aa = find(outdir, camp, 'AA'); at = find(outdir, camp, 'AT')
        if aa: rows[f'{camp} AA'] = run(undirected(aa), seeds)
        if at:
            agents, _, A, _ = load_at(at)
            rows[f'{camp} AT-overlap'] = run(projection(jaccard(A), agents), seeds)
        print(f'  {camp} done')
    tab = pd.DataFrame(rows).T
    pd.set_option('display.width', 140, 'display.float_format', '{:.3f}'.format)
    print('\n================ LOUVAIN SEED STABILITY ================')
    print(tab.to_string())
    tab.to_csv(os.path.join(outdir, 'stability_table.csv'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out', int(sys.argv[2]) if len(sys.argv) > 2 else 30)
