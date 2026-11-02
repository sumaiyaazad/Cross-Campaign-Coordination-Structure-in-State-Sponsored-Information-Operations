#!/usr/bin/env python3
"""
Step 2: structural metrics + degree distributions for the AA and AT graphs.

Usage:  python structure.py out/          # out/ holds the *_AA.csv.gz files
Writes: structure_table.csv  and  degree_dist.png
"""
import sys, os, glob
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['armenia', 'ghana', 'cuba']


def gini(x):
    """Gini coefficient of a non-negative array. 0 = all equal, 1 = maximally concentrated."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def load(path):
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    G = nx.from_pandas_edgelist(df, 'src', 'dst', edge_attr='weight',
                                create_using=nx.DiGraph)
    return df, G


def aa_metrics(df, G):
    n, e = G.number_of_nodes(), G.number_of_edges()
    U = G.to_undirected()                       # for clustering / components
    wdeg = [d for _, d in G.degree(weight='weight')]
    comps = sorted(nx.weakly_connected_components(G), key=len, reverse=True)
    return {
        'nodes': n,
        'edges': e,
        'density': e / (n * (n - 1)) if n > 1 else np.nan,
        'reciprocity': nx.reciprocity(G),
        'mean_w_degree': np.mean(wdeg),
        'median_w_degree': np.median(wdeg),
        'degree_gini': gini([d for _, d in G.degree()]),
        'weight_gini': gini(df['weight'].values),
        'clustering': nx.average_clustering(U),
        'n_components': len(comps),
        'largest_comp_frac': len(comps[0]) / n if n else np.nan,
        'pct_weight_retweet': 100 * df['w_rt'].sum() / df['weight'].sum(),
    }


def at_metrics(df, G):
    agents = set(df['src']);  targets = set(df['dst'])
    e = len(df)
    out_deg = df.groupby('src')['weight'].sum()
    in_deg = df.groupby('dst')['weight'].sum()
    return {
        'agents': len(agents),
        'targets': len(targets),
        'edges': e,
        'density': e / (len(agents) * len(targets)),
        'mean_targets_per_agent': df.groupby('src')['dst'].nunique().mean(),
        'agent_outdeg_gini': gini(out_deg.values),
        'target_indeg_gini': gini(in_deg.values),
        'pct_targets_hit_once': 100 * (df.groupby('dst').size() == 1).mean(),
        'pct_weight_retweet': 100 * df['w_rt'].sum() / df['weight'].sum(),
    }


def ccdf(vals):
    v = np.sort(np.asarray(vals))
    v = v[v > 0]
    return v, 1.0 - np.arange(len(v)) / len(v)


def main(outdir):
    aa_rows, at_rows, data = {}, {}, {}
    for camp in ORDER:
        hits = glob.glob(os.path.join(outdir, f'*{camp}*_AA.csv.gz'))
        if not hits:
            print(f'  [skip] no AA file for {camp}');  continue
        aa_df, aa_G = load(hits[0])
        at_df, at_G = load(hits[0].replace('_AA', '_AT'))
        aa_rows[camp] = aa_metrics(aa_df, aa_G)
        at_rows[camp] = at_metrics(at_df, at_G)
        data[camp] = (aa_G, at_df)

    aa_t = pd.DataFrame(aa_rows);  at_t = pd.DataFrame(at_rows)
    pd.set_option('display.width', 120, 'display.float_format', '{:.4f}'.format)
    print('\n================ AGENT-AGENT (internal coordination) ================')
    print(aa_t.to_string())
    print('\n================ AGENT-TARGET (outward reach) =======================')
    print(at_t.to_string())

    pd.concat([aa_t.add_prefix('AA_'), at_t.add_prefix('AT_')]) \
      .to_csv(os.path.join(outdir, 'structure_table.csv'))

    # ---- degree distributions, log-log CCDF ----
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    colors = {'armenia': '#1b6ca8', 'ghana': '#c2571a', 'cuba': '#2e7d4f'}
    for camp, (aa_G, at_df) in data.items():
        c = colors[camp]
        for i, (vals, lab) in enumerate([
                ([d for _, d in aa_G.out_degree(weight='weight')], 'AA weighted out-degree'),
                ([d for _, d in aa_G.in_degree(weight='weight')],  'AA weighted in-degree'),
                (at_df.groupby('dst')['weight'].sum().values,      'AT target in-degree')]):
            x, y = ccdf(vals)
            ax[i].plot(x, y, marker='.', ls='none', ms=4, color=c, label=camp, alpha=.75)
            ax[i].set(xscale='log', yscale='log', xlabel=lab,
                      ylabel='P(X >= x)' if i == 0 else '')
    for a in ax:
        a.legend(fontsize=8, frameon=False)
        a.grid(alpha=.2, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'degree_dist.png'), dpi=160)
    print(f"\nwrote {outdir}/structure_table.csv and {outdir}/degree_dist.png")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out')
