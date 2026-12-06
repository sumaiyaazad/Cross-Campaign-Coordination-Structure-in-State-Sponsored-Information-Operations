#!/usr/bin/env python3
"""
Step 4: a null model for the agent-target (AT) graphs.

Question : do campaign accounts share outside targets more than chance,
           given how many targets each account contacted and how many
           accounts each target was contacted by?
Observed : pairwise Jaccard overlap between agents' target sets; summary
           statistics of that matrix, including the modularity Q of Louvain
           groups on the overlap-weighted agent graph.
Null     : Curveball re-dealing of the binary agent x target matrix. Every
           agent keeps its out-degree and every target keeps its in-degree.
           Burn-in 20N trades, then one sample every 5N trades (N = agents).
Report   : observed value, null mean/sd, z, two-sided empirical p (floored).

Usage : python bipartite_null.py out/ [n_iter]            (default 500)
Writes: out/bipartite_null_table.csv
        out/bipartite_null.png
"""
import sys, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from at_common import (ORDER, SEED, COLORS, find, load_at, rows_from_csr,
                       csr_from_rows, jaccard, summary, curveball)

STATS = ['mean_jaccard', 'median_jaccard', 'frac_pairs_sharing', 'p95_jaccard',
         'frac_pairs_ge_0.5', 'Q_projection']
BURN_MULT, THIN_MULT = 20, 5


def main(outdir, n_iter=500):
    rng = np.random.default_rng(SEED)
    rows_out, draws_all = [], {}

    for camp in ORDER:
        path = find(outdir, camp, 'AT')
        if path is None:
            print(f'  [skip] {camp}'); continue
        agents, targets, A, _ = load_at(path)
        n, m = A.shape
        obs, _, _ = summary(jaccard(A), SEED)

        rows = rows_from_csr(A)
        t0 = time.time()
        curveball(rows, BURN_MULT * n, rng)                  # burn-in
        draws = []
        for it in range(n_iter):
            curveball(rows, THIN_MULT * n, rng)
            B = csr_from_rows(rows, m)
            s, _, _ = summary(jaccard(B), int(rng.integers(1e9)))
            draws.append(s)
            if (it + 1) % 50 == 0:
                print(f'    {camp}: {it + 1}/{n_iter} draws, {time.time() - t0:.0f}s', flush=True)
        secs = time.time() - t0
        D = pd.DataFrame(draws)
        draws_all[camp] = (D, obs)

        # sanity: degree sequences untouched
        B = csr_from_rows(rows, m)
        assert np.array_equal(np.asarray(A.sum(1)).ravel(), np.asarray(B.sum(1)).ravel())
        assert np.array_equal(np.asarray(A.sum(0)).ravel(), np.asarray(B.sum(0)).ravel())

        floor = 2 / (n_iter + 1)
        for st in STATS:
            nq = D[st].values; o = obs[st]
            sd = nq.std(ddof=1)
            z = (o - nq.mean()) / sd if sd > 0 else np.nan
            p_hi = (1 + (nq >= o).sum()) / (1 + len(nq))
            p_lo = (1 + (nq <= o).sum()) / (1 + len(nq))
            rows_out.append({'campaign': camp, 'statistic': st, 'agents': n, 'targets': m,
                             'observed': o, 'null_mean': nq.mean(), 'null_sd': sd,
                             'z_score': z, 'p_two_sided': min(1.0, 2 * min(p_hi, p_lo)),
                             'p_floor': floor, 'runs': len(nq), 'secs': round(secs, 1)})
        print(f'  {camp:9s} meanJ obs={obs["mean_jaccard"]:.4f} null={D.mean_jaccard.mean():.4f}; '
              f'Q obs={obs["Q_projection"]:.3f} null={D.Q_projection.mean():.3f}  ({secs:.0f}s)')

    tab = pd.DataFrame(rows_out)
    pd.set_option('display.width', 160, 'display.float_format', '{:.4f}'.format)
    print('\n========== AT TARGET OVERLAP vs BIPARTITE (both-degree-preserving) NULL ==========')
    print(tab.to_string(index=False))
    print('\nnote: p_two_sided cannot go below p_floor; report "p < floor".')
    tab.to_csv(os.path.join(outdir, 'bipartite_null_table.csv'), index=False)

    if draws_all:
        show = [('mean_jaccard', 'mean pairwise Jaccard'),
                ('frac_pairs_sharing', 'share of agent pairs with any common target'),
                ('Q_projection', 'Q of overlap groups')]
        fig, ax = plt.subplots(len(show), len(draws_all),
                               figsize=(4.0 * len(draws_all), 2.6 * len(show)), squeeze=False)
        for j, (camp, (D, obs)) in enumerate(draws_all.items()):
            for i, (st, lab) in enumerate(show):
                a = ax[i][j]
                a.hist(D[st], bins=30, color='#9fb3c8', edgecolor='white')
                a.axvline(obs[st], color=COLORS[camp], lw=2)
                a.set_title(f'{camp}: {lab}' if i == 0 else lab, fontsize=9)
                a.set_xlabel(f'observed = {obs[st]:.4f}', fontsize=8)
                if j == 0: a.set_ylabel('null draws', fontsize=8)
                a.tick_params(labelsize=7); a.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, 'bipartite_null.png'), dpi=160)
        print(f'\nwrote {outdir}/bipartite_null_table.csv, bipartite_null.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'out',
         int(sys.argv[2]) if len(sys.argv) > 2 else 500)
