#!/usr/bin/env python3
"""
Reproduce every number and figure in ``docs/manuscript``.

Run from the repository root (or pass ``--output-root``)::

    MPLBACKEND=Agg PYTHONPATH=DMBD DMBD/.venv/bin/python \\
        DMBD/benchmarks/run_manuscript_analysis.py --output-root output \\
        --compare docs/manuscript/reference_results.json

Outputs
-------
``<root>/data/manuscript_results.json``   every reported quantity
``<root>/data/static_benchmark.csv``       per-condition static summaries
``<root>/data/lag_benchmark.csv``          per-condition lagged summaries
``<root>/figures/fixture_roles.png``       Figure 1
``<root>/figures/static_benchmark.png``    Figure 2
``<root>/figures/lag_benchmark.png``       Figure 3

The deterministic fixture claims are asserted. ``--compare`` additionally
checks every benchmark summary against the committed reference within
``--tolerance`` (seeded runs are reproducible up to floating-point detail).
"""

import argparse
import itertools
import json
import math
import platform
import runpy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DMBD_ROOT = HERE.parent
sys.path.insert(0, str(DMBD_ROOT))

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import scipy  # noqa: E402

from benchmarks.legacy import LegacyMarkovBlanket  # noqa: E402
from benchmarks.metrics import (Tally, score_lagged, score_static,  # noqa: E402
                                summarize_lagged, summarize_static)
from benchmarks.synthetic import (dag_roles, population_correlation,  # noqa: E402
                                  random_dag, random_var1, sample_linear_gaussian,
                                  sample_var1, true_cpdag)
from framework.markov_blanket import (COLLIDER_RULES, DynamicMarkovBlanket,  # noqa: E402
                                      MarkovBlanket, partial_correlation)

# Validated categorical palette (fixed order) plus marker/linestyle as a
# secondary encoding, so identity never rests on color alone.
SERIES = {
    'legacy': ('#257de0', 'o', '-', 'Legacy heuristic (v0.1)'),
    'sepset': ('#f47230', 's', '--', 'PC-stable, first sepset'),
    'maxp': ('#00b894', 'D', '-', 'PC-stable, max-p (default)'),
    'majority': ('#f2a600', '^', ':', 'PC-stable, majority'),
    'conservative': ('#ee7fac', 'v', '-.', 'PC-stable, conservative'),
    'pairwise': ('#f47230', 's', '--', 'Pairwise lagged tests (v0.1, PR 3)'),
    'past': ('#00b894', 'D', '-', 'Past-conditioned tests (default)'),
}
TEXT = '#191919'
MUTED = '#666666'

STATIC_METHODS = ('legacy',) + COLLIDER_RULES
LAG_METHODS = ('pairwise', 'past')


# ---------------------------------------------------------------------------
# Fixture study (deterministic)
# ---------------------------------------------------------------------------

def _roles_new(mb: MarkovBlanket, t: int) -> Dict[str, List[int]]:
    roles = mb.detect_roles(t)
    return {k: roles[k] for k in ('parents', 'children', 'spouses', 'undirected')}


def _roles_legacy(det: LegacyMarkovBlanket, t: int) -> Dict[str, List[int]]:
    parents, children, spouses = det.detect_blanket(t)
    return {'parents': sorted(parents), 'children': sorted(children),
            'spouses': sorted(spouses), 'undirected': []}


def _blanket(roles: Dict[str, List[int]]) -> List[int]:
    return sorted(set().union(*(roles.get(k, []) for k in
                                ('parents', 'children', 'spouses', 'undirected'))))


def static_fixture_study() -> Dict[str, Any]:
    fixture = runpy.run_path(str(DMBD_ROOT / 'tests' / 'test_markov_blanket.py'))
    case = fixture['TestMarkovBlanket']()
    case.setUp()
    data = case.data
    names = list(data.columns)
    new = MarkovBlanket(data)
    legacy = LegacyMarkovBlanket(data)

    rows = []
    for t, name in enumerate(names):
        dag = {'parents': case.expected_parents[t], 'children': case.expected_children[t],
               'spouses': case.expected_spouses[t], 'undirected': []}
        rows.append({
            'target': name,
            'dag_roles': dag,
            'cpdag_roles': case.expected_roles[t],
            'legacy_roles': _roles_legacy(legacy, t),
            'revised_roles': _roles_new(new, t),
        })

    def matches(key: str, ref: str) -> int:
        return sum(_blanket(r[key]) == _blanket(r[ref]) for r in rows)

    def exact(key: str, ref: str) -> int:
        return sum(r[key] == r[ref] for r in rows)

    def reversed_count(key: str) -> int:
        count = 0
        for r in rows:
            dag = r['dag_roles']
            count += sum(j in dag['children'] for j in r[key]['parents'])
            count += sum(j in dag['parents'] for j in r[key]['children'])
        return count

    # Column-order sensitivity: every permutation of the five columns.
    order_study = {}
    for rule in COLLIDER_RULES:
        graphs = set()
        for perm in itertools.permutations(range(len(names))):
            G = MarkovBlanket(data.iloc[:, list(perm)], collider_rule=rule).learn_structure()['cpdag']
            inverse = np.argsort(perm)
            graphs.add(G[np.ix_(inverse, inverse)].tobytes())
        order_study[rule] = len(graphs)

    return {
        'n_samples': int(len(data)),
        'seed': 42,
        'targets': rows,
        'membership_matches': {'legacy': matches('legacy_roles', 'dag_roles'),
                               'revised': matches('revised_roles', 'dag_roles')},
        'dag_role_matches': {'legacy': exact('legacy_roles', 'dag_roles'),
                             'revised': exact('revised_roles', 'dag_roles')},
        'cpdag_role_matches': {'legacy': exact('legacy_roles', 'cpdag_roles'),
                               'revised': exact('revised_roles', 'cpdag_roles')},
        'reversed_orientations': {'legacy': reversed_count('legacy_roles'),
                                  'revised': reversed_count('revised_roles')},
        'distinct_cpdags_over_120_column_orders': order_study,
        'pvalues_x1_x2': {
            'given_x0': new._ci_pvalue(1, 2, [0]),
            'given_x3': new._ci_pvalue(1, 2, [3]),
        },
        'population_partial_corr_x1_x2_given_x3': partial_correlation(
            population_correlation(_static_B(), [1, .3, .4, .3, 1]), 1, 2, [3]),
        'n_ci_tests': int(new.learn_structure()['n_ci_tests']),
    }


def _static_B() -> np.ndarray:
    B = np.zeros((5, 5))
    B[1, 0], B[2, 0], B[3, 1], B[3, 2] = 0.7, 0.6, 0.5, 0.5
    return B


def _min_edge_partial_correlation(B: np.ndarray, noise) -> Dict[str, float]:
    corr = population_correlation(B, noise)
    p = B.shape[0]
    out = {}
    for child, parent in zip(*np.nonzero(B)):
        others = [k for k in range(p) if k not in (child, parent)]
        out[f'X{parent}-X{child}'] = min(
            abs(partial_correlation(corr, int(parent), int(child), list(s)))
            for r in range(len(others) + 1) for s in itertools.combinations(others, r))
    return out


def cognitive_fixture_study(n_seeds: int) -> Dict[str, Any]:
    original = np.zeros((6, 6))
    original[2, 0], original[2, 1], original[3, 0], original[3, 1] = .7, .3, .4, .6
    original[4, 2], original[4, 3], original[5, 2], original[5, 3] = .8, .2, .3, .7
    original_noise = [1, 1, .2, .2, .1, .1]

    revised = np.zeros((6, 6))
    revised[2, 0] = revised[2, 1] = revised[4, 2] = revised[5, 2] = revised[5, 3] = 0.8
    revised_noise = [1, 1, .8, .8, .8, .8]

    fixture = runpy.run_path(str(DMBD_ROOT / 'tests' / 'test_cognitive_identification.py'))
    case = fixture['TestCognitiveIdentification']()
    case.setUp()
    seeded_roles = _roles_new(case.mb, 2)
    seeded_structures = case.ci.identify_cognitive_structures(2, threshold=0.1)

    want = {'parents': [0, 1], 'children': [4, 5], 'spouses': [3], 'undirected': []}
    hits = 0
    for s in range(n_seeds):
        X = sample_linear_gaussian(revised, 200, np.random.default_rng(5000 + s), revised_noise)
        hits += _roles_new(MarkovBlanket(X), 2) == want

    original_min = _min_edge_partial_correlation(original, original_noise)
    revised_min = _min_edge_partial_correlation(revised, revised_noise)
    return {
        'original_min_edge_partial_corr': original_min,
        'original_weakest_edge': min(original_min, key=original_min.get),
        'revised_min_edge_partial_corr': revised_min,
        'revised_weakest_edge': min(revised_min, key=revised_min.get),
        'seeded_target_x2_roles': seeded_roles,
        'seeded_target_x2_structures': seeded_structures,
        'seeded_spurious_edges': _spurious_edges(case.mb, revised),
        'role_recovery_rate_x2_n200': hits / n_seeds,
        'role_recovery_seeds': n_seeds,
    }


def _spurious_edges(mb: MarkovBlanket, B: np.ndarray) -> List[str]:
    adj = mb.learn_structure()['adjacency']
    truth = (B != 0) | (B.T != 0)
    return [f'X{i}-X{j}' for i, j in itertools.combinations(range(B.shape[0]), 2)
            if adj[i, j] and not truth[i, j]]


def dynamic_fixture_study() -> Dict[str, Any]:
    fixture = runpy.run_path(str(DMBD_ROOT / 'tests' / 'test_markov_blanket.py'))
    case = fixture['TestDynamicMarkovBlanket']()
    case.setUp()
    out: Dict[str, Any] = {'lag_shape': list(case.dmb.lagged_data.shape)}
    for mode in ('past', 'pairwise'):
        dmb = DynamicMarkovBlanket(case.data, time_column='time', lag=1, lag_conditioning=mode)
        lag_members = {f'X{t}': dmb.detect_dynamic_blanket(t)['dynamic_classifications']['lag_1']['blanket']
                       for t in range(5)}
        out[f'lag_members_{mode}'] = lag_members
        out[f'targets_with_lag_members_{mode}'] = sum(bool(v) for v in lag_members.values())

    # The #3 reproduction: y_t is driven by x_{t-1}.
    rng = np.random.default_rng(0)
    n = 400
    x, y, z = np.zeros(n), np.zeros(n), rng.normal(size=n)
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.normal()
        y[t] = 0.9 * x[t - 1] + 0.3 * rng.normal()
    frame = pd.DataFrame({'x': x, 'y': y, 'z': z})
    out['pr3_example_lag_parents_of_y'] = {
        mode: DynamicMarkovBlanket(frame, lag=1, lag_conditioning=mode)
        .detect_dynamic_blanket(1)['dynamic_components']['lag_1']['parents']
        for mode in ('pairwise', 'past')
    }
    return out


# ---------------------------------------------------------------------------
# Benchmarks (seeded, replicated)
# ---------------------------------------------------------------------------

def _mean_ci(values: List[float]):
    arr = np.array([v for v in values if not math.isnan(v)], dtype=float)
    if len(arr) == 0:
        return float('nan'), float('nan')
    half = 1.96 * arr.std(ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return float(arr.mean()), float(half)


def static_benchmark(sizes, replicates: int, n_vars: int, degree: float) -> pd.DataFrame:
    records = []
    for n in sizes:
        per_rep: Dict[str, List[Dict[str, float]]] = {m: [] for m in STATIC_METHODS}
        pooled = {m: Tally() for m in STATIC_METHODS}
        seconds = {m: 0.0 for m in STATIC_METHODS}
        cpdag_exact = {m: 0 for m in COLLIDER_RULES}
        parent_labels = {m: 0 for m in STATIC_METHODS}
        for r in range(replicates):
            rng = np.random.default_rng([n, r])
            B = random_dag(n_vars, degree, rng)
            X = sample_linear_gaussian(B, n, rng)
            G_true = true_cpdag(B)
            for method in STATIC_METHODS:
                start = time.perf_counter()
                if method == 'legacy':
                    det = LegacyMarkovBlanket(X)
                    est = {t: _roles_legacy(det, t) for t in range(n_vars)}
                else:
                    mb = MarkovBlanket(X, collider_rule=method)
                    est = {t: _roles_new(mb, t) for t in range(n_vars)}
                    cpdag_exact[method] += np.array_equal(mb.learn_structure()['cpdag'], G_true)
                seconds[method] += time.perf_counter() - start
                parent_labels[method] += sum(len(e['parents']) for e in est.values())
                tally = Tally()
                score_static(B, est, tally)
                score_static(B, est, pooled[method])
                per_rep[method].append(summarize_static(tally))
        for method in STATIC_METHODS:
            rec = {'n': n, 'method': method, 'replicates': replicates,
                   'seconds_per_graph': seconds[method] / replicates,
                   'parent_labels': parent_labels[method],
                   'cpdag_exact_rate': (cpdag_exact[method] / replicates
                                        if method in cpdag_exact else float('nan'))}
            for key, value in summarize_static(pooled[method]).items():
                rec[key] = value
                rec[key + '_ci'] = _mean_ci([d[key] for d in per_rep[method]])[1]
            records.append(rec)
    return pd.DataFrame(records)


def lag_benchmark(lengths, replicates: int, n_vars: int) -> pd.DataFrame:
    records = []
    for T in lengths:
        per_rep: Dict[str, List[Dict[str, float]]] = {m: [] for m in LAG_METHODS}
        pooled = {m: Tally() for m in LAG_METHODS}
        for r in range(replicates):
            rng = np.random.default_rng([T, r, 1])
            A = random_var1(n_vars, rng)
            X = pd.DataFrame(sample_var1(A, T, rng))
            for method in LAG_METHODS:
                dmb = DynamicMarkovBlanket(X, lag=1, lag_conditioning=method)
                est = {i: dmb._lag_roles(i, 1)['parents'] for i in range(n_vars)}
                tally = Tally()
                score_lagged(A, est, tally)
                score_lagged(A, est, pooled[method])
                per_rep[method].append(summarize_lagged(tally))
        for method in LAG_METHODS:
            rec = {'T': T, 'method': method, 'replicates': replicates}
            for key, value in summarize_lagged(pooled[method]).items():
                rec[key] = value
                rec[key + '_ci'] = _mean_ci([d[key] for d in per_rep[method]])[1]
            records.append(rec)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style_axis(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.8)
    ax.set_axisbelow(True)


def figure_fixture(static: Dict[str, Any], path: Path) -> None:
    role_letter = {'parents': 'P', 'children': 'C', 'spouses': 'S', 'undirected': 'U'}
    role_color = {'P': '#257de0', 'C': '#f47230', 'S': '#00b894', 'U': '#bdbdbd'}
    panels = (('dag_roles', 'Generating DAG'), ('cpdag_roles', 'Identifiable (CPDAG)'),
              ('legacy_roles', 'Legacy heuristic'), ('revised_roles', 'Revised detector'))
    names = [r['target'] for r in static['targets']]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout='constrained')
    for ax, (key, title) in zip(axes, panels):
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(len(names) - 0.5, -0.5)
        for r, row in enumerate(static['targets']):
            ax.add_patch(plt.Rectangle((r - 0.5, r - 0.5), 1, 1, color='#f2f2f2'))
            for role, letter in role_letter.items():
                for c in row[key].get(role, []):
                    ax.add_patch(plt.Rectangle((c - 0.45, r - 0.45), 0.9, 0.9,
                                               color=role_color[letter]))
                    ax.text(c, r, letter, ha='center', va='center', fontsize=9,
                            color='white' if letter != 'U' else TEXT, fontweight='bold')
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel('Blanket member', fontsize=8, color=MUTED)
        ax.tick_params(length=0, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('Target', fontsize=8, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=role_color[l]) for l in 'PCSU']
    fig.legend(handles, ['P parent', 'C child', 'S spouse', 'U undirected (not identifiable)'],
               loc='outside lower center', ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _series_plot(ax, frame: pd.DataFrame, x: str, metric: str, methods, ylabel: str):
    for method in methods:
        sub = frame[frame['method'] == method].sort_values(x)
        if sub[metric].isna().all():
            continue
        color, marker, ls, label = SERIES[method]
        ax.errorbar(sub[x], sub[metric], yerr=sub[metric + '_ci'], color=color, marker=marker,
                    linestyle=ls, linewidth=2, markersize=6, capsize=2, label=label,
                    markeredgecolor='white', markeredgewidth=0.8)
    ax.set_xscale('log')
    ax.set_xticks(sorted(frame[x].unique()), [str(v) for v in sorted(frame[x].unique())])
    ax.minorticks_off()
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
    ax.set_ylim(-0.02, 1.02)
    _style_axis(ax)


def figure_static(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout='constrained')
    specs = (('blanket_f1', 'Blanket membership F1'),
             ('identifiable_orientation_accuracy', 'Correct direction,\nidentifiable edges'),
             ('unidentifiable_overclaim_rate', 'Direction asserted,\nunidentifiable edges'))
    for ax, (metric, label) in zip(axes, specs):
        _series_plot(ax, frame, 'n', metric, STATIC_METHODS, label)
        ax.set_xlabel('Sample size n', fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=5, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_lag(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout='constrained')
    for ax, (metric, label) in zip(axes, (('lag_precision', 'Lag-1 parent precision'),
                                          ('lag_recall', 'Lag-1 parent recall'))):
        _series_plot(ax, frame, 'T', metric, LAG_METHODS, label)
        ax.set_xlabel('Series length T', fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, frameon=False, fontsize=8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def check_fixture_claims(results: Dict[str, Any]) -> None:
    """Assert the deterministic statements made in the manuscript text."""
    s = results['static_fixture']
    assert s['membership_matches'] == {'legacy': 5, 'revised': 5}, s['membership_matches']
    assert s['dag_role_matches'] == {'legacy': 2, 'revised': 2}, s['dag_role_matches']
    assert s['cpdag_role_matches'] == {'legacy': 1, 'revised': 5}, s['cpdag_role_matches']
    assert s['reversed_orientations'] == {'legacy': 4, 'revised': 0}, s['reversed_orientations']
    assert s['distinct_cpdags_over_120_column_orders'] == {
        'maxp': 1, 'majority': 1, 'conservative': 1, 'sepset': 2}
    assert results['static_benchmark_legacy_parent_labels'] == 0
    c = results['cognitive_fixture']
    assert c['original_weakest_edge'] == 'X1-X2'
    assert c['seeded_target_x2_roles'] == {'parents': [0, 1], 'children': [4, 5],
                                           'spouses': [3], 'undirected': []}
    d = results['dynamic_fixture']
    assert d['lag_shape'] == [80, 10]
    assert d['pr3_example_lag_parents_of_y'] == {'pairwise': [0, 1], 'past': [0]}


def compare_with_reference(results: Dict[str, Any], reference: Dict[str, Any],
                           tolerance: float) -> List[str]:
    problems = []
    for table in ('static_benchmark', 'lag_benchmark'):
        key_cols = ('n', 'method') if table == 'static_benchmark' else ('T', 'method')
        ref_rows = {tuple(r[k] for k in key_cols): r for r in reference[table]}
        for row in results[table]:
            ref = ref_rows.get(tuple(row[k] for k in key_cols))
            if ref is None:
                problems.append(f'{table}: no reference row for {row}')
                continue
            for metric, value in row.items():
                if metric.endswith('_ci') or metric == 'seconds_per_graph' or metric in key_cols:
                    continue
                expected = ref.get(metric)
                if isinstance(value, float) and isinstance(expected, (int, float)):
                    if math.isnan(value) and math.isnan(expected):
                        continue
                    if not abs(value - expected) <= tolerance:
                        problems.append(f'{table} {row[key_cols[0]]} {row["method"]} {metric}: '
                                        f'{value:.4f} vs reference {expected:.4f}')
    return problems


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--output-root', type=Path, default=Path('output'))
    parser.add_argument('--replicates', type=int, default=40)
    parser.add_argument('--quick', action='store_true',
                        help='Smoke test: 3 replicates, two sizes, no reference comparison')
    parser.add_argument('--compare', type=Path, help='Reference JSON to compare against')
    parser.add_argument('--tolerance', type=float, default=0.02)
    parser.add_argument('--write-reference', type=Path,
                        help='Also write the benchmark tables to this JSON path')
    args = parser.parse_args(argv)

    sizes = (100, 250, 500, 1000, 2000)
    lengths = (100, 250, 500, 1000, 2000)
    replicates = args.replicates
    cognitive_seeds = 300
    if args.quick:
        sizes, lengths, replicates, cognitive_seeds = (100, 500), (100, 500), 3, 20

    data_dir = args.output_root / 'data'
    fig_dir = args.output_root / 'figures'
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    results: Dict[str, Any] = {
        'config': {'static_sizes': list(sizes), 'lag_lengths': list(lengths),
                   'replicates': replicates, 'static_n_vars': 10, 'static_expected_degree': 2.0,
                   'lag_n_vars': 5, 'alpha': 0.05, 'cognitive_seeds': cognitive_seeds},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'pandas': pd.__version__},
    }
    results['static_fixture'] = static_fixture_study()
    results['cognitive_fixture'] = cognitive_fixture_study(cognitive_seeds)
    results['dynamic_fixture'] = dynamic_fixture_study()

    static = static_benchmark(sizes, replicates, n_vars=10, degree=2.0)
    lagged = lag_benchmark(lengths, replicates, n_vars=5)
    results['static_benchmark_legacy_parent_labels'] = int(
        static.loc[static['method'] == 'legacy', 'parent_labels'].sum())
    static.to_csv(data_dir / 'static_benchmark.csv', index=False)
    lagged.to_csv(data_dir / 'lag_benchmark.csv', index=False)
    results['static_benchmark'] = static.to_dict(orient='records')
    results['lag_benchmark'] = lagged.to_dict(orient='records')
    results['runtime_seconds'] = time.time() - started
    check_fixture_claims(results)

    figure_fixture(results['static_fixture'], fig_dir / 'fixture_roles.png')
    figure_static(static, fig_dir / 'static_benchmark.png')
    figure_lag(lagged, fig_dir / 'lag_benchmark.png')

    clean = _jsonable(results)
    (data_dir / 'manuscript_results.json').write_text(json.dumps(clean, indent=2) + '\n')
    if args.write_reference:
        reference = {k: clean[k] for k in ('config', 'static_benchmark', 'lag_benchmark')}
        args.write_reference.write_text(json.dumps(reference, indent=2) + '\n')

    print(f"Wrote {data_dir} and {fig_dir} in {results['runtime_seconds']:.1f} s")
    if args.compare and not args.quick:
        reference = json.loads(args.compare.read_text())
        problems = compare_with_reference(clean, _restore_nan(reference), args.tolerance)
        if problems:
            print('Differences from the reference results:')
            print('\n'.join(problems))
            return 1
        print(f'All benchmark summaries match {args.compare} within {args.tolerance}.')
    return 0


def _restore_nan(obj):
    if isinstance(obj, dict):
        return {k: _restore_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_restore_nan(v) for v in obj]
    return float('nan') if obj is None else obj


if __name__ == '__main__':
    sys.exit(main())
