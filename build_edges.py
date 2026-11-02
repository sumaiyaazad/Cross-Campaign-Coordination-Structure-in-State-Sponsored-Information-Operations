#!/usr/bin/env python3
"""
Step 1: build agent-agent (AA) and agent-target (AT) edge lists from a raw
X/Twitter Information Operations campaign CSV.

Edges are MERGED on (src, dst): one row per ordered pair, with the retweet and
mention counts kept as separate columns so the breakdown survives without
affecting any graph computation.

Usage:  python build_edges.py ghana_mar2020.csv out/
"""
import ast, sys, os
from collections import Counter
import pandas as pd

NEEDED = ['userid', 'is_retweet', 'retweet_userid', 'user_mentions']
CHUNK  = 200_000


def parse_mentions(cell):
    """user_mentions is a stringified python list of hashed userids."""
    if not isinstance(cell, str) or cell in ('', '[]'):
        return []
    try:
        v = ast.literal_eval(cell)
    except (ValueError, SyntaxError):
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else []


def build(csv_path):
    agents = set()
    rt  = Counter()   # (src, dst) -> retweet count
    mn  = Counter()   # (src, dst) -> mention count
    n_rows = n_rt = n_rt_with_target = n_mention_events = 0

    reader = pd.read_csv(csv_path, usecols=NEEDED, dtype=str,
                         chunksize=CHUNK, low_memory=False)
    for chunk in reader:
        n_rows += len(chunk)
        src_col = chunk['userid'].fillna('')
        agents.update(s for s in src_col if s)

        is_rt = chunk['is_retweet'].fillna('').str.lower().eq('true')
        n_rt += int(is_rt.sum())

        # retweet edges
        sub = chunk.loc[is_rt, ['userid', 'retweet_userid']].fillna('')
        for s, d in zip(sub['userid'], sub['retweet_userid']):
            if s and d:
                n_rt_with_target += 1
                if s != d:
                    rt[(s, d)] += 1

        # mention edges
        for s, cell in zip(src_col, chunk['user_mentions']):
            if not s:
                continue
            for d in parse_mentions(cell):
                n_mention_events += 1
                if d and s != d:
                    mn[(s, d)] += 1

    # one row per ordered pair
    pairs = set(rt) | set(mn)
    df = pd.DataFrame(
        [(s, d, rt.get((s, d), 0), mn.get((s, d), 0)) for s, d in pairs],
        columns=['src', 'dst', 'w_rt', 'w_mention'])
    df['weight'] = df['w_rt'] + df['w_mention']
    df = df[['src', 'dst', 'weight', 'w_rt', 'w_mention']]

    inside = df['dst'].isin(agents)
    aa = df[inside].reset_index(drop=True)
    at = df[~inside].reset_index(drop=True)

    stats = dict(rows=n_rows, agents=len(agents), retweets=n_rt,
                 rt_with_target=n_rt_with_target,
                 mention_events=n_mention_events,
                 aa_edges=len(aa), at_edges=len(at),
                 aa_nodes=len(set(aa['src']) | set(aa['dst'])),
                 at_agents=at['src'].nunique(),
                 at_targets=at['dst'].nunique(),
                 aa_weight=int(aa['weight'].sum()),
                 at_weight=int(at['weight'].sum()))
    return aa, at, stats


if __name__ == '__main__':
    csv_path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    name = os.path.basename(csv_path).replace('.csv', '')
    aa, at, st = build(csv_path)
    aa.to_csv(f'{outdir}/{name}_AA.csv.gz', index=False, compression='gzip')
    at.to_csv(f'{outdir}/{name}_AT.csv.gz', index=False, compression='gzip')

    print(f'\n=== {name} ===')
    print(f"  tweets                {st['rows']:>12,}")
    print(f"  attributed accounts   {st['agents']:>12,}")
    print(f"  retweets              {st['retweets']:>12,}")
    print(f"   ...with a target id  {st['rt_with_target']:>12,}")
    print(f"  mention events        {st['mention_events']:>12,}")
    print(f"  AA  nodes / edges     {st['aa_nodes']:>6,} / {st['aa_edges']:,}")
    print(f"  AT  agents / targets  {st['at_agents']:>6,} / {st['at_targets']:,}")
    print(f"  AT  edges             {st['at_edges']:>12,}")
    tot = st['aa_weight'] + st['at_weight']
    gross = st['rt_with_target'] + st['mention_events']
    print(f"  --- integrity ---")
    print(f"  interaction events    {gross:>12,}")
    print(f"  edge weight retained  {tot:>12,}")
    print(f"  self-loops dropped    {gross - tot:>12,}   <- must be >= 0")
