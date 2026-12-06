#!/usr/bin/env python3
"""
Turn the result CSVs in out/ into LaTeX table bodies in report/tables/.
Every number in the report comes from here, so a rerun of the pipeline
followed by `python make_tables.py` refreshes the report.

Usage: python make_tables.py out/ report/tables/
"""
import sys, os
import numpy as np, pandas as pd

ORDER = ['armenia', 'ghana', 'cuba']
NAMES = {'armenia': 'Armenia', 'ghana': 'Ghana', 'cuba': 'Cuba'}


def w(path, text):
    # the body ends with \bottomrule: \input{...} followed by \bottomrule in the main file breaks under XeTeX
    open(path, 'w').write(text.rstrip('\n') + '\n\\bottomrule\n')
    print('wrote', path)


def fmt(x, d=3):
    if isinstance(x, str): return x
    if x is None or (isinstance(x, float) and np.isnan(x)): return '--'
    if float(x).is_integer() and abs(x) >= 1: return f'{int(x):,}'
    return f'{x:.{d}f}'


def pstr(p, floor):
    return f'$<{floor:.3f}$' if p <= floor + 1e-12 else f'{p:.3f}'


def main(outdir, tabdir):
    S = pd.read_csv(os.path.join(outdir, 'structure_table.csv'), index_col=0)

    # ---- structure ----
    def g(kind, key, c):
        v = S.loc[key, f'{kind}_{c}']               # 'edges'/'density' exist for both AA and AT rows
        return v.dropna().iloc[0] if isinstance(v, pd.Series) else v
    rows = [
        ('AA accounts (nodes)', 'AA', 'nodes', 0), ('AA directed edges', 'AA', 'edges', 0),
        ('AA density', 'AA', 'density', 3), ('AA reciprocity', 'AA', 'reciprocity', 3),
        ('AA clustering', 'AA', 'clustering', 3), ('AA weight Gini', 'AA', 'weight_gini', 3),
        ('AT agents / outside targets', None, None, 0), ('AT edges', 'AT', 'edges', 0),
        ('mean targets per agent', 'AT', 'mean_targets_per_agent', 1),
        ('target in-degree Gini', 'AT', 'target_indeg_gini', 3),
        ('\\% targets contacted once', 'AT', 'pct_targets_hit_once', 1),
    ]
    L = []
    for lab, kind, key, d in rows:
        if key is None:
            cells = [f"{int(g('AT', 'agents', c)):,} / {int(g('AT', 'targets', c)):,}" for c in ORDER]
        else:
            cells = [fmt(g(kind, key, c), d) if d else f'{int(g(kind, key, c)):,}' for c in ORDER]
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    w(os.path.join(tabdir, 'structure.tex'), '\n'.join(L) + '\n')

    # ---- modularity vs three nulls ----
    C = pd.read_csv(os.path.join(outdir, 'community_table.csv'), index_col=0).apply(pd.to_numeric, errors='coerce')
    D = pd.read_csv(os.path.join(outdir, 'diagnostic_table.csv'), index_col=0)
    U = pd.read_csv(os.path.join(outdir, 'unweighted_null_table.csv'), index_col=0)
    L = []
    for c in ORDER:
        zf = C.loc['z_score', c]; zw = D.loc['z_weights_only', c]; zt = U.loc['z_score', c]
        ns = lambda z: '' if abs(z) >= 2 else ' ns'
        L.append(f"{NAMES[c]} & {C.loc['Q_observed', c]:.3f} / {C.loc['Q_null_mean', c]:.3f} & {zf:+.2f}{ns(zf)} & "
                 f"{zw:+.2f}{ns(zw)} & {U.loc['Q_obs_unweighted', c]:.3f} / {U.loc['null_mean', c]:.3f} & {zt:+.2f}{ns(zt)} \\\\")
    w(os.path.join(tabdir, 'modularity.tex'), '\n'.join(L) + '\n')

    # ---- bipartite null ----
    B = pd.read_csv(os.path.join(outdir, 'bipartite_null_table.csv'))
    labels = {'mean_jaccard': 'mean overlap (Jaccard)',
              'frac_pairs_sharing': 'share of pairs with a common target',
              'p95_jaccard': '95th percentile overlap',
              'Q_projection': '$Q$ of overlap groups'}
    L = []
    for st, lab in labels.items():
        cells = []
        for c in ORDER:
            r = B[(B.campaign == c) & (B.statistic == st)]
            if len(r) == 0: cells.append('-- & -- & --'); continue
            r = r.iloc[0]
            cells.append(f"{r.observed:.3f} & {r.null_mean:.3f} $\\pm$ {r.null_sd:.3f} & {r.z_score:+.1f}")
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    w(os.path.join(tabdir, 'bipartite.tex'), '\n'.join(L) + '\n')
    # p floor note
    floors = B.groupby('campaign').p_floor.first().to_dict()
    pvals = {(r.campaign, r.statistic): (r.p_two_sided, r.p_floor) for r in B.itertuples()}
    L = []
    for st, lab in labels.items():
        cells = [pstr(*pvals[(c, st)]) if (c, st) in pvals else '--' for c in ORDER]
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    w(os.path.join(tabdir, 'bipartite_p.tex'), '\n'.join(L) + '\n')

    # ---- jaccard / agreement with AA communities ----
    J = pd.read_csv(os.path.join(outdir, 'at_jaccard_table.csv'), index_col=0)
    rows = [('agents / outside targets', None), ('agent pairs', 'agent_pairs'),
            ('mean overlap', 'mean_jaccard'), ('median overlap', 'median_jaccard'),
            ('share of pairs with a common target', 'frac_pairs_sharing'),
            ('share of agents with a partner at overlap $\\geq 0.2$', 'frac_agents_partner_ge_0.2'),
            ('overlap groups (Louvain) / $Q$', None),
            ('agents in both graphs', 'agents_in_both_graphs'),
            ('AMI, AA communities vs overlap groups', 'AMI_aa_vs_overlap'),
            ('ARI, AA communities vs overlap groups', 'ARI_aa_vs_overlap'),
            ('ARI permutation $p$ (2000 shuffles)', 'ARI_perm_p')]
    L = []
    for lab, key in rows:
        if key is None and lab.startswith('agents /'):
            cells = [f"{int(J.loc['agents', c]):,} / {int(J.loc['targets', c]):,}" for c in ORDER]
        elif key is None:
            cells = [f"{int(J.loc['n_groups', c])} / {J.loc['Q_projection', c]:.3f}" for c in ORDER]
        elif key in ('agent_pairs', 'agents_in_both_graphs'):
            cells = [f"{int(J.loc[key, c]):,}" for c in ORDER]
        else:
            cells = [f"{J.loc[key, c]:.3f}" for c in ORDER]
        L.append(f'{lab} & ' + ' & '.join(cells) + r' \\')
    w(os.path.join(tabdir, 'jaccard.tex'), '\n'.join(L) + '\n')

    # ---- roles ----
    R = pd.read_csv(os.path.join(outdir, 'roles_table.csv'), index_col=0).apply(pd.to_numeric, errors='coerce')
    role_rows = [('R1', 'ultra-peripheral ($P<0.05$)'), ('R2', 'peripheral'), ('R3', 'non-hub connector ($P\\geq0.62$)'),
                 ('R4', 'non-hub kinless ($P\\geq0.80$)'), ('R5', 'provincial hub'), ('R6', 'connector hub'), ('R7', 'kinless hub')]
    L = [f"accounts in AA graph / communities & " + ' & '.join(f"{int(R.loc['nodes', c])} / {int(R.loc['communities', c])}" for c in ORDER) + r' \\']
    for code, lab in role_rows:
        key = [i for i in R.index if i.startswith(code + '_')][0]
        L.append(f'{lab} & ' + ' & '.join(f"{int(R.loc[key, c])}" for c in ORDER) + r' \\')
    L.append(r'\midrule')
    L.append('median participation $P$ & ' + ' & '.join(f"{R.loc['median_participation', c]:.2f}" for c in ORDER) + r' \\')
    L.append('\\% of accounts with $P\\geq0.62$ & ' + ' & '.join(f"{R.loc['pct_nonhub_connector_or_kinless', c]:.0f}" for c in ORDER) + r' \\')
    def rho(key, pk):
        out = []
        for c in ORDER:
            r = R.loc[key, c]; p = R.loc[pk, c]
            out.append(f"{r:+.2f}" + (' ns' if p >= 0.05 else ''))
        return ' & '.join(out)
    L.append('Spearman $\\rho$: AA degree vs outside targets & ' + rho('spearman_degree_vs_at_targets', 'p_degree') + r' \\')
    L.append('Spearman $\\rho$: $z$ vs outside targets & ' + rho('spearman_z_vs_at_targets', 'p_z') + r' \\')
    L.append('Spearman $\\rho$: $P$ vs outside targets & ' + rho('spearman_P_vs_at_targets', 'p_P') + r' \\')
    L.append('AT agents absent from AA graph & ' + ' & '.join(f"{int(R.loc['at_agents_absent_from_AA', c])}" for c in ORDER) + r' \\')
    w(os.path.join(tabdir, 'roles.tex'), '\n'.join(L) + '\n')

    # ---- stability ----
    T = pd.read_csv(os.path.join(outdir, 'stability_table.csv'), index_col=0)
    L = []
    for idx, r in T.iterrows():
        camp, kind = idx.split(' ', 1)
        L.append(f"{NAMES[camp]} & {'AA graph' if kind == 'AA' else 'AT overlap groups'} & "
                 f"{r.Q_mean:.3f} $\\pm$ {r.Q_sd:.3f} & {int(r.communities_min)}--{int(r.communities_max)} & "
                 f"{r.ARI_mean:.2f} & {r.ARI_min:.2f} \\\\")
    w(os.path.join(tabdir, 'stability.tex'), '\n'.join(L) + '\n')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out', sys.argv[2] if len(sys.argv) > 2 else 'report/tables')
