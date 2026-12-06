#!/usr/bin/env python3
"""
Step 6: hub and bridge roles in each agent-agent (AA) graph, and whether
internal hubs are also the accounts that reach outsiders.

Roles follow Guimera & Amaral (2005). For node i in Louvain community s:
  within-module degree z_i = (k_is - mean_s) / sd_s    (k_is = links into own community)
  participation      P_i = 1 - sum_s (k_is / k_i)^2    (0 = all links inside own community)
Hubs have z >= 2.5. Non-hubs: R1 ultra-peripheral P<.05, R2 peripheral P<.62,
R3 connector P<.80, R4 kinless P>=.80. Hubs: R5 provincial P<.30,
R6 connector P<.75, R7 kinless P>=.75. Degrees are unweighted (standard
definition); weighted variants are written alongside.

Outward reach per account = number of distinct outside targets in the AT
graph. Spearman correlations relate AA position to AT reach.

Usage : python hubs_bridges.py out/
Writes: out/roles_<campaign>.csv   (one row per account)
        out/roles_table.csv        (summary per campaign)
        out/roles.png
"""
import sys, os
import numpy as np, pandas as pd, networkx as nx
from networkx.algorithms.community import louvain_communities
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from at_common import ORDER, SEED, COLORS, find

ROLE_NAMES = {'R1': 'ultra-peripheral', 'R2': 'peripheral', 'R3': 'non-hub connector',
              'R4': 'non-hub kinless', 'R5': 'provincial hub', 'R6': 'connector hub',
              'R7': 'kinless hub'}


def undirected(path):
    df = pd.read_csv(path, dtype={'src': str, 'dst': str})
    df['a'] = np.minimum(df['src'], df['dst']); df['b'] = np.maximum(df['src'], df['dst'])
    agg = df.groupby(['a', 'b'], as_index=False)['weight'].sum()
    return nx.from_pandas_edgelist(agg, 'a', 'b', edge_attr='weight')


def role(z, P):
    if z >= 2.5:
        return 'R5' if P < 0.30 else ('R6' if P < 0.75 else 'R7')
    return 'R1' if P < 0.05 else ('R2' if P < 0.62 else ('R3' if P < 0.80 else 'R4'))


def zp(G, memb, weight=None):
    """Within-module degree z and participation coefficient P for every node."""
    nodes = list(G.nodes())
    comms = sorted(set(memb.values()))
    k_is = {n: {} for n in nodes}
    for u, v, d in G.edges(data=True):
        w = d['weight'] if weight else 1.0
        k_is[u][memb[v]] = k_is[u].get(memb[v], 0) + w
        k_is[v][memb[u]] = k_is[v].get(memb[u], 0) + w
    k = {n: sum(k_is[n].values()) for n in nodes}
    kin = {n: k_is[n].get(memb[n], 0.0) for n in nodes}
    z, P = {}, {}
    for s in comms:
        members = [n for n in nodes if memb[n] == s]
        vals = np.array([kin[n] for n in members])
        mu, sd = vals.mean(), vals.std(ddof=0)
        for n in members:
            z[n] = (kin[n] - mu) / sd if sd > 0 else 0.0
    for n in nodes:
        P[n] = 1 - sum((x / k[n]) ** 2 for x in k_is[n].values()) if k[n] > 0 else 0.0
    return k, kin, z, P


def main(outdir):
    rows, pts = {}, {}
    for camp in ORDER:
        aa_path = find(outdir, camp, 'AA'); at_path = find(outdir, camp, 'AT')
        if aa_path is None:
            print(f'  [skip] {camp}'); continue
        G = undirected(aa_path)
        parts = louvain_communities(G, weight='weight', seed=SEED)
        memb = {n: i for i, p in enumerate(parts) for n in p}

        saved = os.path.join(outdir, f'communities_{camp}.csv')
        if os.path.exists(saved):
            sv = pd.read_csv(saved, dtype={'node': str}).set_index('node')['community']
            same = all(sv[n] == memb[n] for n in memb) if set(sv.index) == set(memb) else False
            # labels may be permuted; compare as partitions
            from sklearn.metrics import adjusted_rand_score
            ari = adjusted_rand_score([sv[n] for n in G.nodes()], [memb[n] for n in G.nodes()])
            print(f'    {camp}: partition vs communities_{camp}.csv ARI={ari:.3f}')

        k, kin, z, P = zp(G, memb)
        kw, kinw, zw, Pw = zp(G, memb, weight='weight')

        at = pd.read_csv(at_path, dtype={'src': str, 'dst': str})
        reach = at.groupby('src')['dst'].nunique()
        at_w = at.groupby('src')['weight'].sum()

        T = pd.DataFrame({
            'community': pd.Series(memb), 'degree': pd.Series(k), 'degree_in_community': pd.Series(kin),
            'z_within': pd.Series(z), 'participation': pd.Series(P),
            'strength': pd.Series(kw), 'z_within_weighted': pd.Series(zw), 'participation_weighted': pd.Series(Pw),
        }).rename_axis('node')
        T['role'] = [role(a, b) for a, b in zip(T.z_within, T.participation)]
        T['role_name'] = T.role.map(ROLE_NAMES)
        T['at_targets'] = reach.reindex(T.index).fillna(0).astype(int)
        T['at_weight'] = at_w.reindex(T.index).fillna(0).astype(int)
        T.sort_values('z_within', ascending=False).to_csv(os.path.join(outdir, f'roles_{camp}.csv'))

        counts = T.role.value_counts().reindex(list(ROLE_NAMES), fill_value=0)
        rho_k, p_k = spearmanr(T.degree, T.at_targets)
        rho_z, p_z = spearmanr(T.z_within, T.at_targets)
        rho_P, p_P = spearmanr(T.participation, T.at_targets)
        hubs = T[T.z_within >= 2.5]; nonhubs = T[T.z_within < 2.5]
        agents_at_only = len(set(reach.index) - set(T.index))
        rows[camp] = {
            'nodes': len(T), 'communities': len(parts),
            'community_sizes': str(sorted((len(p) for p in parts), reverse=True)),
            **{f'{r}_{ROLE_NAMES[r]}': int(counts[r]) for r in ROLE_NAMES},
            'n_hubs': len(hubs), 'pct_hubs': 100 * len(hubs) / len(T),
            'pct_nonhub_connector_or_kinless': 100 * (nonhubs.participation >= 0.62).mean(),
            'median_participation': T.participation.median(),
            'median_at_targets_hubs': hubs.at_targets.median() if len(hubs) else np.nan,
            'median_at_targets_nonhubs': nonhubs.at_targets.median(),
            'spearman_degree_vs_at_targets': rho_k, 'p_degree': p_k,
            'spearman_z_vs_at_targets': rho_z, 'p_z': p_z,
            'spearman_P_vs_at_targets': rho_P, 'p_P': p_P,
            'at_agents_absent_from_AA': agents_at_only,
            'pct_at_targets_reached_by_hubs': 100 * hubs.at_targets.sum() / T.at_targets.sum() if T.at_targets.sum() else np.nan,
        }
        pts[camp] = T
        print(f'  {camp:9s} {len(T)} nodes, {len(parts)} communities, hubs={len(hubs)}; '
              f'rho(degree, AT reach)={rho_k:+.2f} (p={p_k:.3g}); rho(P, AT reach)={rho_P:+.2f}')

    tab = pd.DataFrame(rows)
    pd.set_option('display.width', 140, 'display.float_format', '{:.3f}'.format, 'display.max_colwidth', 60)
    print('\n================ HUB / BRIDGE ROLES (Guimera-Amaral) ================')
    print(tab.to_string())
    tab.to_csv(os.path.join(outdir, 'roles_table.csv'))

    fig, ax = plt.subplots(1, len(pts), figsize=(4.2 * len(pts), 3.4), squeeze=False)
    for j, (camp, T) in enumerate(pts.items()):
        a = ax[0][j]
        size = 8 + 22 * np.log10(1 + T.at_targets)
        a.scatter(T.participation, T.z_within, s=size, color=COLORS[camp], alpha=.65,
                  edgecolor='white', lw=.5)
        a.axhline(2.5, color='grey', ls='--', lw=.8)
        for x in (0.62, 0.80): a.axvline(x, color='grey', ls=':', lw=.6)
        a.set(title=f'{camp}: {len(T)} accounts, {T.community.nunique()} communities',
              xlabel='participation P (0 = all links inside own community)',
              ylabel='within-community degree z' if j == 0 else '')
        a.set_xlim(-0.03, 1.0); a.set_ylim(min(-3.3, T.z_within.min() - .2), max(3.6, T.z_within.max() + .4))
        a.grid(alpha=.2)
        a.text(0.01, 2.55, 'hub threshold z = 2.5', ha='left', va='bottom', fontsize=7, color='grey')
        a.text(0.71, a.get_ylim()[0] + .1, 'connector', ha='center', va='bottom', fontsize=7, color='grey')
        a.text(0.90, a.get_ylim()[0] + .1, 'kinless', ha='center', va='bottom', fontsize=7, color='grey')
    fig.text(0.5, -0.02, 'marker size grows with the number of outside targets the account contacted',
             ha='center', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'roles.png'), dpi=160, bbox_inches='tight')
    print(f'\nwrote {outdir}/roles_table.csv, roles_*.csv, roles.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out')
