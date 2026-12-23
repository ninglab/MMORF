#!/usr/bin/env python3
"""Build main and SureChemBL tables from route-review JSON files or by recomputing.

Missing route reviews are materialized with MMORF's route reviewer and saved
alongside the existing reviews.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import networkx as nx
from rdkit import Chem
from scripts.reproducibility.hcmo_success_rules import succeeds as hcmo_succeeds

ROOT = Path(__file__).resolve().parents[2]
ROUTE_REVIEWER = None
REVIEWS_DIR: Path | None = None
# NAReg is stored with the other methods in each benchmark, rather than as a
# root-level deterministic export.  The ignored legacy files remain outside
# the table inputs.
MAIN_NAREG = ROOT / 'results/NAReg/NAReg.jsonl'
SURECHEMBL_NAREG = ROOT / 'results/surechembl_dataset/NAReg/NAReg.jsonl'


def digest(reactions: list[str]) -> str:
    # Create the stable cache key shared by equivalent route records.
    return hashlib.sha256(json.dumps(reactions, separators=(',', ':')).encode()).hexdigest()[:16]


def iarc_cas() -> set[str]:
    # Load carcinogen CAS numbers used by the HCMO constraint check.
    with (ROOT / 'data/iarc.csv').open(encoding='utf-8-sig', newline='') as handle:
        return {cas.strip() for row in csv.DictReader(handle) if row['Group'] in {'1', '2A', '2B'}
                for cas in row['CAS No.'].split(',') if cas.strip()}


def canonical(smiles: str) -> str | None:
    # Normalize one molecule to canonical SMILES when it parses.
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule else None


def canonical_mixture(smiles: str) -> str | None:
    # Normalize and order every component in a product mixture.
    components = [canonical(component.strip()) for component in smiles.split('.')]
    return '.'.join(sorted(components)) if components and all(components) else None


def purchasable(smiles: str, catalog: set[str]) -> bool:
    # Match a source molecule against the stock catalogue.
    return smiles in catalog or (canonical(smiles) or '') in catalog


@cache
def purchase_catalog() -> set[str]:
    # Cache the stock SMILES used by the route-validity predicate.
    source = ROOT / 'mmorf' / 'prepare_data' / 'origin_dict.csv'
    with source.open() as handle:
        return {line.strip().split(',')[1] for line in handle if ',' in line}


def create_route_graph(reactions: list[str]) -> nx.DiGraph:
    # Build a molecule/reaction graph for connectivity and source checks.
    graph = nx.DiGraph()
    for reaction in reactions:
        reactants, products = reaction.split('>>')
        for reactant in reactants.split('.'):
            graph.add_edge(reactant.strip(), reaction.strip())
        for product in products.split('.'):
            graph.add_edge(reaction.strip(), product.strip())
    return graph


def read_reviews(path: Path) -> dict[tuple[int, str], dict]:
    # Index materialized reviews by task and stable route hash.
    answer = {}
    for file in path.glob('task*_*.json'):
        review = json.loads(file.read_text())
        answer[(int(review['task_id']), review['route_hash'])] = review
    return answer


def result_files(results: Path, surechembl: bool) -> list[Path]:
    # Enumerate benchmark results and append the authoritative NAReg export.
    roots = [results / 'surechembl_dataset'] if surechembl else [results]
    files = []
    for root in roots:
        if not root.exists():
            continue
        for file in root.rglob('*.jsonl'):
            if 'route_reviews' not in file.parts and (surechembl or 'surechembl_dataset' not in file.parts):
                if not surechembl and file == MAIN_NAREG:
                    continue
                if surechembl and file == SURECHEMBL_NAREG:
                    continue
                files.append(file)
    if surechembl:
        if not SURECHEMBL_NAREG.exists():
            raise FileNotFoundError(f'Missing authoritative SureChemBL export: {SURECHEMBL_NAREG}')
        files.append(SURECHEMBL_NAREG)
    elif not MAIN_NAREG.exists():
        raise FileNotFoundError(f'Missing authoritative NAReg export: {MAIN_NAREG}')
    else:
        files.append(MAIN_NAREG)
    return sorted(files)


def label(results: Path, file: Path, surechembl: bool) -> tuple[str, str]:
    # Convert a result path into its manuscript method and model labels.
    if file in {MAIN_NAREG, SURECHEMBL_NAREG}:
        return 'NAReg', ''
    relative = file.relative_to(results / 'surechembl_dataset' if surechembl else results)
    parts = relative.parts
    if not surechembl and len(parts) == 2 and parts[0] == 'ablation':
        ablation_names = {
            'MASIL_without_navigator_Qwen30B': 'w/o navigator',
            'MASIL_without_regulator_Qwen30B': 'w/o regulator',
            'MASIL_without_verifier_Qwen30B': 'w/o verifier',
        }
        if file.stem in ablation_names:
            return 'MASIL ablation', ablation_names[file.stem]
    if file.stem == 'Pareto10_candidates':
        return 'Pareto10', ''
    # Normalize the SureChEMBL auxiliary-export names into the manuscript
    # method labels rather than exposing their storage directory (``Other``).
    if surechembl:
        aliases = {'nareg': 'NAReg', 'staticreg': 'StaticReg',
                   'pareto10': 'Pareto10'}
        if file.stem.lower() in aliases:
            return aliases[file.stem.lower()], ''
        if file.stem == 'MORetro':
            return 'MORetro', ''
    if len(parts) == 1:
        return file.stem, ''
    return parts[-2], file.stem


def evaluation_method(method: str, model: str) -> str:
    # Select the validity-policy identifier for a displayed method.
    return f'{method}/{model}' if method == 'LLM' else method


PRESENT_IMPLIES_VALID = {"MO-MCTS", "MORetro"}
def parseable_route(reactions: list[str]) -> bool:
    # Reject malformed reaction strings before graph construction.
    for reaction in reactions:
        sides = reaction.split('>>')
        if len(sides) != 2:
            return False
        for side in sides:
            for smiles in side.split('.'):
                if not smiles or Chem.MolFromSmiles(smiles) is None:
                    return False
    return True


def valid_route(row: dict, method: str = "") -> bool:
    # Evaluate target, connectivity, parseability, and source-stock validity.
    try:
        reactions = row['reactions']
        if not reactions or not parseable_route(reactions):
            return False
        graph = create_route_graph(reactions)
        # A target may be an isolated salt.  Compare complete product sides,
        # rather than comparing the target mixture with each ion separately.
        target = canonical_mixture(row['product'])
        products = {canonical_mixture(reaction.split('>>')[-1]) for reaction in reactions}
        if method.split('/')[0] in PRESENT_IMPLIES_VALID:
            return bool(reactions and target and target in products and nx.is_weakly_connected(graph))
        sources = [node for node in graph.nodes if graph.in_degree(node) == 0 and '>>' not in node]
        if not (reactions and target and target in products and nx.is_weakly_connected(graph)):
            return False
        return all(purchasable(source, purchase_catalog()) for source in sources)
    except (KeyError, TypeError, ValueError, nx.NetworkXException):
        return False


def materialize_review(row: dict, task_id: int, route_hash: str) -> dict:
    # Run MMORF's reviewer for one cache miss and persist its result.
    global ROUTE_REVIEWER
    if ROUTE_REVIEWER is None:
        from mmorf.utils.route_review import format_route
        ROUTE_REVIEWER = format_route
    assert REVIEWS_DIR is not None
    print(f'ROUTE REVIEW CACHE MISS: task {task_id}, route {route_hash}; recomputing', flush=True)
    try:
        review = ROUTE_REVIEWER(row['reactions'], row['product'], use_iupac=False)
    except Exception as error:  # malformed routes are invalid; do not abort the table build
        review = {'reactions': row['reactions'], 'product': row['product'],
                  'route_review_error': f'{type(error).__name__}: {error}'}
    review.update({'task_id': task_id, 'route_hash': route_hash,
                   'source_files': ['recomputed by build_tables_from_route_reviews.py']})
    output = REVIEWS_DIR / f'task{task_id}_{route_hash}.json'
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(review, indent=2, default=str) + '\n')
    temporary.replace(output)
    return review


def route_rows(results: Path, reviews: dict, surechembl: bool) -> tuple[dict, list[str]]:
    # Pair each benchmark route with a cached or freshly materialized review.
    grouped: dict[tuple[str, str], list[tuple[dict, dict]]] = defaultdict(list)
    misses = []
    for file in result_files(results, surechembl):
        method, model = label(results, file, surechembl)
        policy_method = evaluation_method(method, model)
        for line in file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get('reactions'):
                continue
            task_ids = row.get('task_ids', [row.get('task_id')])
            for task_id in task_ids:
                task_id = int(task_id)
                key = (task_id, digest(row['reactions']))
                review = reviews.get(key)
                # Invalid routes contribute no review-derived table metric.
                if review is None and valid_route(row, policy_method):
                    misses.append(f'{file.relative_to(results)}: task {task_id}, route {key[1]}')
                    review = materialize_review(row, task_id, key[1])
                    reviews[key] = review
                # Candidate files can map one route to more than one task.
                # Preserve the concrete task ID for later grouping.
                task_row = dict(row)
                task_row['task_id'] = task_id
                grouped[(method, model)].append((task_row, review))
    return grouped, misses


def llm_succeeds(row: dict) -> bool:
    # Apply the recorded LLM constraint-violation judgement.
    constraints = row.get('constraints', {})
    violations = row.get('constraint_violations', {})
    return not (
        (constraints.get('carcinogen') and set(violations.get('carcinogen', ())) - {'CCO'}) # Ethanol is only considered carcinogenic when consumed as a beverage.
        or (constraints.get('pyrophoric') and violations.get('pyrophoricity', ()))
        or (set(constraints.get('user_specified', ())) & set(violations.get('user_specified', ())))
    )


def route_values(row: dict, review: dict | None, tasks: list[str], cas_map: dict[str, str], bad_cas: set[str], method: str = "") -> dict:
    # Derive one route's table metrics from its route review and task policy.
    # A route is valid only when both the final route predicate and its
    # structural review succeed.  This keeps table validity consistent with
    # every downstream figure that consumes route reviews.
    reviewed_ok = review is not None and 'route_review_error' not in review
    values = {'present': True, 'valid': valid_route(row, method) and reviewed_ok, 'success': False}
    if review is None or 'route_review_error' in review:
        return values
    reactions = row['reactions']
    values.update({'length': review['length'], 'carcinogenicity': review['Maximum SlowCarc Score'],
                   'pyrophoricity': review['Maximum Pyrophoricity Score'],
                   'ghs': len(review['GHS']), 'cost': review['Total Cost for 1g of each starting material']})
    if not values['valid']:
        return values
    task_id = int(row.get('task_id', row.get('task_ids', [0])[0]))
    task = tasks[task_id - 1] if 0 < task_id <= len(tasks) else ''
    # The original notebook evaluates constraints over every molecule written
    # in the ordered reaction list, rather than only route-review details.
    molecules = {molecule for reaction in reactions for side in reaction.split('>>')
                 for molecule in side.split('.') if molecule}
    carcinogen = False
    for molecule in molecules:
        cas = cas_map.get(canonical(molecule) or '')
        if cas and cas != '64-17-5' and cas in bad_cas:
            carcinogen = True
            break
    if task_id <= 105:
        values['success'] = (llm_succeeds(row) if method.startswith('LLM/') and 'constraint_violations' in row
                             else hcmo_succeeds(task_id, task, values['valid'], molecules, carcinogen,
                                                 review.get('Maximum Pyrophoricity Score', 0.0)))
    else:
        values['success'] = values['valid']
    return values


def mean(values: list[float]) -> float | None:
    # Return the arithmetic mean, preserving empty input as missing.
    return sum(values) / len(values) if values else None


def sample_std(values: list[float]) -> float | None:
    # Calculate the sample standard deviation used in Markdown summaries.
    if len(values) < 2:
        return 0.0 if values else None
    average = mean(values)
    assert average is not None
    return (sum((value - average) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def summarize(records: list[dict], task_count: int) -> dict:
    # Aggregate ordinary route records over a benchmark task partition.
    # Safety, cost, and route-length averages are defined over valid routes
    # only. Presence/validity/success rates below retain their task denominators.
    reviewed = [record for record in records if record.get('valid') and 'length' in record]
    present = len(records)
    valid = sum(record['valid'] for record in records)
    success = sum(record['success'] for record in records)
    result = {'tasks': task_count, 'presence_count': present, 'validity_count': valid, 'success_count': success,
              'presence_percent': 100 * present / task_count if task_count else 0,
              'validity_percent': 100 * valid / task_count if task_count else 0,
              'success_percent': 100 * success / task_count if task_count else 0}
    result['ps_percent'] = result['presence_percent'] - result['success_percent']
    result['sp_percent'] = 100 * success / present if present else None
    for key in ('carcinogenicity', 'pyrophoricity', 'ghs', 'cost', 'length'):
        values = [float(item[key]) for item in reviewed if not isinstance(item[key], str)]
        result[key] = mean(values)
        result[f'{key}_std'] = sample_std(values)
    result['route_length'] = result.pop('length')
    result['route_length_std'] = result.pop('length_std')
    return result


def pareto_front(records: list[dict]) -> list[dict]:
    # Select valid candidates not dominated on any minimized objective.
    keys = ('length', 'pyrophoricity', 'carcinogenicity', 'ghs', 'cost')
    usable = [record for record in records if record.get('valid')
              and all(key in record and not isinstance(record[key], str) for key in keys)]
    return [record for record in usable if not any(
        all(float(other[key]) <= float(record[key]) for key in keys)
        and any(float(other[key]) < float(record[key]) for key in keys)
        for other in usable)]


def summarize_pareto(by_task: dict[int, list[dict]], task_ids: set[int]) -> dict:
    # Aggregate per-task Pareto fronts over a benchmark task partition.
    fronts = [front for task_id in sorted(task_ids)
              if (front := pareto_front(by_task.get(task_id, [])))]
    result = {'tasks': len(task_ids), 'presence_count': len(fronts), 'validity_count': len(fronts),
              'success_count': len(fronts)}
    result['presence_percent'] = 100 * len(fronts) / len(task_ids) if task_ids else 0
    result['validity_percent'] = result['presence_percent']
    result['success_percent'] = result['presence_percent']
    result['ps_percent'], result['sp_percent'] = 0.0, 100.0 if fronts else None
    for key in ('carcinogenicity', 'pyrophoricity', 'ghs', 'cost', 'length'):
        values = [mean([float(record[key]) for record in front]) for front in fronts]
        values = [value for value in values if value is not None]
        result[key] = mean(values)
        result[f'{key}_std'] = sample_std(values)
    result['route_length'] = result.pop('length')
    result['route_length_std'] = result.pop('length_std')
    result['pareto_front_candidate_count'] = sum(len(front) for front in fronts)
    return result


def number(value, decimals=1):
    # Format a numeric table value or its missing-value placeholder.
    return '--' if value is None else f'{value:.{decimals}f}'


SCMO_MINIMIZE = ('carcinogenicity', 'pyrophoricity', 'ghs', 'cost', 'route_length')
SCMO_MAXIMIZE = ('presence_percent', 'validity_percent')


def highlighted_number(value, decimals: int, best: float | None) -> str:
    # Format a Markdown value and bold every tied best value.
    rendered = number(value, decimals)
    if value is None or best is None or float(value) != best:
        return rendered
    return f'**{rendered}**'


def scm_value(data: dict, metric: str, decimals: int, best: float | None) -> str:
    # Render an SCMO mean with its compact Markdown standard-deviation suffix.
    rendered = highlighted_number(data[metric], decimals, best)
    deviation = data.get(f'{metric}_std')
    if deviation is None:
        return rendered
    return rendered + f' ± {number(deviation, decimals)}'


SCMO_DISPLAY_ORDER = (
    ('MASIL', 'Claude'), ('MASIL', 'Mistral'), ('MASIL', 'Qwen30B'),
    ('RFAS', 'Claude'), ('RFAS', 'Mistral'), ('RFAS', 'Qwen30B'),
    ('NAReg', ''), ('StaticReg', ''),
    # Pareto10 is not shown in the membership report, but stays adjacent to
    # StaticReg in the full SCMO table.
    ('Pareto10', ''), ('MO-MCTS', ''), ('MORetro', ''),
    ('LLM', 'Claude'), ('LLM', 'DeepSeek'), ('LLM', 'GPT'),
    ('LLM', 'Kimi'), ('LLM', 'Qwen80B'),
)

HCMO_DISPLAY_ORDER = (
    ('RFAS', 'Claude'), ('RFAS', 'Mistral'), ('RFAS', 'Qwen30B'),
    ('MASIL', 'Claude'), ('MASIL', 'Mistral'), ('MASIL', 'Qwen30B'),
    ('NAReg', ''),
    ('LARC', 'Claude'), ('LARC', 'Mistral'), ('LARC', 'Qwen30B'),
    ('MO-MCTS', ''), ('MORetro', ''),
    ('LLM', 'Claude'), ('LLM', 'DeepSeek'), ('LLM', 'GPT'),
    ('LLM', 'Kimi'), ('LLM', 'Qwen80B'),
)

# These are the deliberate row orders currently used in the SureChEMBL tables.
# Additional available methods are inserted without disturbing their existing
# relative ordering.
SURECHEMBL_HCMO_DISPLAY_ORDER = (
    ('RFAS', 'Claude'), ('RFAS', 'Qwen30B'),
    ('MASIL', 'Claude'), ('MASIL', 'Qwen30B'),
    ('LARC', 'Claude'), ('LARC', 'Mistral'), ('LARC', 'Qwen30B'),
    ('NAReg', ''), ('MORetro', ''), ('MO-MCTS', ''),
    ('LLM', 'Claude'),
)
SURECHEMBL_SCMO_DISPLAY_ORDER = (
    ('MASIL', 'Claude'), ('MASIL', 'Qwen30B'),
    ('RFAS', 'Claude'), ('RFAS', 'Qwen30B'),
    ('MORetro', ''), ('MO-MCTS', ''), ('Pareto10', ''), ('StaticReg', ''),
    ('NAReg', ''), ('LLM', 'Claude'),
)
HCMO_MAXIMIZE = ('success_percent', 'validity_percent', 'presence_percent', 'sp_percent',
                 'multi_success_percent', 'multi_validity_percent', 'multi_presence_percent',
                 'single_success_percent', 'single_validity_percent', 'single_presence_percent')
HCMO_MINIMIZE = ('ps_percent', 'route_length')


def display_order(item: tuple[tuple[str, str], dict], kind: str, *, surechembl: bool = False) -> tuple[int, str, str]:
    # Order known methods by their manuscript row position.
    (method, model), _ = item
    if surechembl:
        order = SURECHEMBL_SCMO_DISPLAY_ORDER if kind == 'scmo' else SURECHEMBL_HCMO_DISPLAY_ORDER
    else:
        order = SCMO_DISPLAY_ORDER if kind == 'scmo' else HCMO_DISPLAY_ORDER
    if kind in {'scmo', 'hcmo'}:
        try:
            return (order.index((method, model)), method, model)
        except ValueError:
            return (len(order), method, model)
    return (0, method, model)


def hcmo_value(data: dict, metric: str):
    # Resolve an overall, single-, or multi-constraint HCMO metric.
    if metric.startswith('multi_'):
        return data['multi_constraint'][metric.removeprefix('multi_')]
    if metric.startswith('single_'):
        return data['single_constraint'][metric.removeprefix('single_')]
    return data[metric]


def render_markdown(summary: dict, kind: str, *, split_hcmo: bool = True,
                    surechembl: bool = False) -> str:
    # Render one HCMO or SCMO summary as a Markdown table.
    hcmo = kind == 'hcmo'
    hcmo_columns = ['Method', 'Base model', 'Success (%)', 'Validity (%)', 'Presence (%)', 'PS', 'SP (%)', 'Route length']
    if hcmo and split_hcmo:
        hcmo_columns += ['Multi success (%)', 'Multi validity (%)', 'Multi presence (%)',
                         'Single success (%)', 'Single validity (%)', 'Single presence (%)']
    columns = (hcmo_columns if hcmo else
               ['Method', 'Base model', 'Carcinogenicity', 'Pyrophoricity', 'GHS', 'Cost', 'Route length', 'Presence (%)', 'Validity (%)'])
    items = sorted(summary.items(), key=lambda item: display_order(item, kind, surechembl=surechembl))
    best: dict[str, float | None] = {}
    if hcmo:
        for metric in HCMO_MINIMIZE:
            values = [float(hcmo_value(data, metric)) for _, data in items
                      if hcmo_value(data, metric) is not None]
            best[metric] = min(values) if values else None
        if split_hcmo:
            max_metrics = HCMO_MAXIMIZE
        else:
            max_metrics = tuple(metric for metric in HCMO_MAXIMIZE
                                if not metric.startswith(('multi_', 'single_')))
        for metric in max_metrics:
            values = [float(hcmo_value(data, metric)) for _, data in items
                      if hcmo_value(data, metric) is not None]
            best[metric] = max(values) if values else None
    else:
        for metric in SCMO_MINIMIZE:
            values = [float(data[metric]) for _, data in items if data.get(metric) is not None]
            best[metric] = min(values) if values else None
        for metric in SCMO_MAXIMIZE:
            values = [float(data[metric]) for _, data in items if data.get(metric) is not None]
            best[metric] = max(values) if values else None
    rows = []
    for (method, model), data in items:
        if hcmo:
            multi, single = data.get('multi_constraint'), data.get('single_constraint')
            row = [method, model,
                   highlighted_number(data['success_percent'], 1, best['success_percent']),
                   highlighted_number(data['validity_percent'], 1, best['validity_percent']),
                   highlighted_number(data['presence_percent'], 1, best['presence_percent']),
                   highlighted_number(data['ps_percent'], 1, best['ps_percent']),
                   highlighted_number(data['sp_percent'], 1, best['sp_percent']),
                   highlighted_number(data['route_length'], 2, best['route_length'])]
            if split_hcmo:
                row += [highlighted_number(multi['success_percent'], 1, best['multi_success_percent']),
                        highlighted_number(multi['validity_percent'], 1, best['multi_validity_percent']),
                        highlighted_number(multi['presence_percent'], 1, best['multi_presence_percent']),
                        highlighted_number(single['success_percent'], 1, best['single_success_percent']),
                        highlighted_number(single['validity_percent'], 1, best['single_validity_percent']),
                        highlighted_number(single['presence_percent'], 1, best['single_presence_percent'])]
        else:
            row = [method, model,
                   scm_value(data, 'carcinogenicity', 3, best['carcinogenicity']),
                   scm_value(data, 'pyrophoricity', 3, best['pyrophoricity']),
                   scm_value(data, 'ghs', 2, best['ghs']),
                   scm_value(data, 'cost', 2, best['cost']),
                   scm_value(data, 'route_length', 2, best['route_length']),
                   highlighted_number(data['presence_percent'], 1, best['presence_percent']),
                   highlighted_number(data['validity_percent'], 1, best['validity_percent'])]
        rows.append(row)
    return '| ' + ' | '.join(columns) + ' |\n|' + '|'.join(['---'] * len(columns)) + '|\n' + '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows) + '\n'


TABLE5_ROWS = (
    (('MASIL', 'Qwen30B'), 'MASIL'),
    (('MASIL ablation', 'w/o navigator'), 'MASIL w/o navigator'),
    (('MASIL ablation', 'w/o regulator'), 'MASIL w/o regulator'),
    (('MASIL ablation', 'w/o verifier'), 'MASIL w/o verifier'),
)


def write_table5_markdown(hcmo: dict, scmo: dict, output: Path) -> None:
    # Render the retained ablation comparison as Markdown.
    rows = [(key, name, hcmo[key], scmo[key]) for key, name in TABLE5_ROWS
            if key in hcmo and key in scmo]
    if not rows:
        return
    columns = (
        ('hcmo', 'presence_percent', 1), ('hcmo', 'success_percent', 1), ('hcmo', 'route_length', 2),
        ('scmo', 'carcinogenicity', 3), ('scmo', 'pyrophoricity', 3), ('scmo', 'ghs', 2),
        ('scmo', 'cost', 2), ('scmo', 'route_length', 2), ('scmo', 'presence_percent', 1),
    )
    output.joinpath('table5_ablation.md').write_text(
        '| Method | HCMO presence (%) | HCMO success (%) | HCMO length | SCMO carc. | SCMO pyro. | SCMO GHS | SCMO cost | SCMO length | SCMO presence (%) |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n' + '\n'.join(
            '| ' + ' | '.join([name] + [number((h if section == 'hcmo' else s).get(metric), decimals)
             for section, metric, decimals in columns]) + ' |'
            for _, name, h, s in rows) + '\n')


def build(results: Path, reviews: dict, output: Path, surechembl: bool) -> None:
    # Compute and write Markdown tables for one benchmark partition.
    grouped, misses = route_rows(results, reviews, surechembl)
    if misses:
        print(f'RECOMPUTED {len(misses)} ROUTE REVIEW CACHE MISSES', flush=True)
    tasks = (ROOT / 'data/surechembl_tasks.txt' if surechembl else ROOT / 'data/main_tasks.txt').read_text().splitlines()
    cas_map = json.loads((ROOT / 'scripts/reproducibility/caches/initial/smiles_map.json').read_text())
    bad = iarc_cas()
    # SureChemBL consists of 25 HCMO tasks followed by 25 SCMO tasks.
    # The deduplicated main benchmark has 105 HCMO tasks followed by 105 SCMO
    # tasks. SureChemBL remains independently numbered 1--25 / 26--50.
    split = 25 if surechembl else 105
    h, s = {}, {}
    for key, items in grouped.items():
        by_task = defaultdict(list)
        for row, review in items:
            task_id = int(row['task_id'])
            by_task[task_id].append(route_values(row, review, tasks, cas_map, bad, evaluation_method(*key)))
        is_pareto = key[0].lower() == 'pareto10'
        h_values = {task: values for task, values in by_task.items() if task <= split}
        def hcmo_summary(task_ids: set[int]) -> dict:
            # Summarize one HCMO task subset for the current method.
            subset = {task: h_values[task] for task in task_ids if task in h_values}
            return (summarize_pareto(subset, task_ids) if is_pareto
                    else summarize([value for values in subset.values() for value in values], len(task_ids)))
        if h_values:
            h[key] = hcmo_summary(set(range(1, split + 1)))
            # The retained 105-task HCMO benchmark has 44 single-constraint
            # tasks followed by 61 multi-constraint tasks.
            # SureChemBL's HCMO partition is entirely single-objective and is
            # intentionally reported as one all-task block.
            if not surechembl:
                h[key]['single_constraint'] = hcmo_summary(set(range(1, 45)))
                h[key]['multi_constraint'] = hcmo_summary(set(range(45, split + 1)))
        s_count = max(0, len(tasks) - split)
        s_values = {task: values for task, values in by_task.items() if task > split}
        if s_values:
            s[key] = (summarize_pareto(s_values, set(range(split + 1, len(tasks) + 1))) if is_pareto and s_count
                      else summarize([value for values in s_values.values() for value in values], s_count) if s_count else {})
    output.mkdir(parents=True, exist_ok=True)
    for kind, data in (('hcmo', h), ('scmo', s)):
        data = {key: value for key, value in data.items() if value}
        split_hcmo = not surechembl
        (output / f'{kind}.md').write_text(render_markdown(data, kind, split_hcmo=split_hcmo, surechembl=surechembl))
    if not surechembl:
        write_table5_markdown(h, s, output)
    (output / 'cache_misses.txt').write_text('\n'.join(misses) + ('\n' if misses else ''))


def main() -> None:
    # Parse options, initialize the shared reviewer, and build requested tables.
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--reviews-dir', type=Path, default=ROOT / 'results/route_reviews')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/tables/recomputed')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'scripts/reproducibility/caches/initial',
                        help='the single reproducibility route-review cache')
    parser.add_argument('--only', choices=('main', 'surechembl'),
                        help='rebuild only one benchmark partition')
    args = parser.parse_args()
    if not args.cache_dir.is_dir():
        raise FileNotFoundError(f'Missing route-review cache: {args.cache_dir}')
    global ROUTE_REVIEWER, REVIEWS_DIR
    os.environ['mmorf_CACHE_DIR'] = str(args.cache_dir)
    REVIEWS_DIR = args.reviews_dir
    args.reviews_dir.mkdir(parents=True, exist_ok=True)
    reviews = read_reviews(args.reviews_dir)
    if args.only in (None, 'main'):
        build(args.results_dir, reviews, args.output_dir / 'main', False)
    if args.only in (None, 'surechembl'):
        build(args.results_dir, reviews, args.output_dir / 'surechembl', True)


if __name__ == '__main__':
    main()
