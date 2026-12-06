#!/usr/bin/env python3
"""
Step 5: who targets the same outsiders? Pairwise Jaccard overlap between
agents' target sets in each agent-target (AT) graph.

For every pair of campaign accounts, Jaccard = |shared targets| / |targets
either contacted|. Agents are then grouped by overlap (Louvain on the
overlap-weighted agent graph) and those groups are compared with the
communities found in the agent-agent (AA) graph, on agents present in both.
Agreement is scored with adjusted mutual information (AMI) and the adjusted
Rand index (ARI), both 0 for chance agreement; the ARI gets a label-
permutation p-value. Significance of the overlap statistics themselves is
tested separately in bipartite_null.py.

Usage : python at_jaccard.py out/
Writes: out/at_jaccard_table.csv
        out/at_overlap_groups_<campaign>.csv     (agent -> overlap group)
        out/at_jaccard.png
"""
import sys, os
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from at_common import ORDER, SEED, COLORS, find, load_at, jaccard, summary


def aa_partition(path, seed):
    """Same construction as communities.py: weighted undirected AA, Louvain."""
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst']); df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    G = nx.from_pandas_edgelist(agg, 'a', 'b', edge_attr='weight')
    parts = louvain_communities(G, weight='weight', seed=seed)
    return {n: i for i, p in enumerate(parts) for n in p}


def main(outdir):
    rng = np.random.default_rng(SEED)
    rows, curves, heat = {}, {}, {}
    for camp in ORDER:
        path = find(outdir, camp, 'AT')
        if path is None:
            print(f'  [skip] {camp}'); continue
        agents, targets, A, df = load_at(path)
        n = len(agents)
        deg = np.asarray(A.sum(1)).ravel()
        J = jaccard(A)
        s, v, parts = summary(J, SEED)
        memb = {agents[i]: g for g, p in enumerate(parts) for i in p}
        pd.Series(memb, name='overlap_group').rename_axis('agent') \
          .to_csv(os.path.join(outdir, f'at_overlap_groups_{camp}.csv'))

        # per-agent closest partner
        maxJ = J.max(1)

        # compare with AA communities on common agents
        aa_path = find(outdir, camp, 'AA')
        aa = aa_partition(aa_path, SEED)
        common = [a for a in agents if a in aa]
        la = np.array([aa[a] for a in common]); lo = np.array([memb[a] for a in common])
        ami = adjusted_mutual_info_score(la, lo); ari = adjusted_rand_score(la, lo)
        perm = np.array([adjusted_rand_score(la, rng.permutation(lo)) for _ in range(2000)])
        p_ari = (1 + (perm >= ari).sum()) / (1 + len(perm))

        rows[camp] = {
            'agents': n, 'targets': len(targets), 'agent_pairs': len(v),
            **s,
            'frac_agents_partner_ge_0.2': float((maxJ >= 0.2).mean()),
            'agents_in_both_graphs': len(common),
            'AA_communities_on_common': len(set(la)), 'overlap_groups_on_common': len(set(lo)),
            'AMI_aa_vs_overlap': ami, 'ARI_aa_vs_overlap': ari, 'ARI_perm_p': p_ari,
        }
        curves[camp] = v
        # heatmap ordered by overlap group then degree
        o = np.lexsort((-deg, np.array([memb[a] for a in agents])))
        heat[camp] = (J[np.ix_(o, o)], s['Q_projection'])
        print(f'  {camp:9s} meanJ={s["mean_jaccard"]:.4f} sharing={s["frac_pairs_sharing"]:.3f} '
              f'Q={s["Q_projection"]:.3f} groups={s["n_groups"]}  AMI={ami:.3f} ARI={ari:.3f} (p={p_ari:.3f})')

    tab = pd.DataFrame(rows)
    pd.set_option('display.width', 130, 'display.float_format', '{:.4f}'.format)
    print('\n================ AGENT-TARGET OVERLAP (pairwise Jaccard) ================')
    print(tab.to_string())
    tab.to_csv(os.path.join(outdir, 'at_jaccard_table.csv'))

    fig, ax = plt.subplots(1, 1 + len(heat), figsize=(3.6 * (1 + len(heat)), 3.3))
    a = ax[0]
    for camp, v in curves.items():
        x = np.sort(v); y = 1 - np.arange(len(x)) / len(x)
        a.step(x, y, where='post', color=COLORS[camp], lw=1.6, label=camp)
    a.set(xscale='log', yscale='log', xlabel='Jaccard overlap between two agents',
          ylabel='share of agent pairs at or above', title='pairwise overlap (CCDF)')
    a.set_xlim(1e-3, 1.05); a.legend(fontsize=8); a.grid(alpha=.2)
    for j, (camp, (M, Q)) in enumerate(heat.items(), 1):
        a = ax[j]
        im = a.imshow(M, cmap='Greys', vmin=0, vmax=min(1, np.percentile(M[M > 0], 99)) if (M > 0).any() else 1,
                      interpolation='nearest', aspect='equal')
        a.set(title=f'{camp} (Q = {Q:.2f})', xticks=[], yticks=[])
        a.set_xlabel(f'{M.shape[0]} agents, sorted by overlap group', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'at_jaccard.png'), dpi=160)
    print(f'\nwrote {outdir}/at_jaccard_table.csv, at_overlap_groups_*.csv, at_jaccard.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out')
