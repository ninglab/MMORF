#!/usr/bin/env python3
"""Score one synthesis route and emit its review plus requested violations."""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
from pathlib import Path

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
INITIAL_CACHE = ROOT / 'scripts/reproducibility/caches/initial'


def route_molecules(route: list[str]) -> set[str]:
    # Extract every nonempty molecule written in the route's reaction SMILES.
    return {molecule for reaction in route for side in reaction.split('>>')
            for molecule in side.split('.') if molecule}


def canonical(smiles: str) -> str | None:
    # Return canonical SMILES for a parseable molecule.
    molecule = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(molecule, canonical=True) if molecule else None


def carcinogenic_molecules(molecules: set[str]) -> list[str]:
    # Identify route molecules whose cached CAS number occurs in the IARC data.
    cas_map = json.loads((INITIAL_CACHE / 'smiles_map.json').read_text())
    with (ROOT / 'data/iarc.csv').open(encoding='utf-8-sig', newline='') as handle:
        iarc = {cas.strip() for row in csv.DictReader(handle) if row['Group'] in {'1', '2A', '2B'}
                for cas in row['CAS No.'].split(',') if cas.strip()}
    return sorted(molecule for molecule in molecules
                  if (cas := cas_map.get(canonical(molecule) or '')) in iarc and cas != '64-17-5')


def read_route(value: str) -> list[str]:
    # Parse an inline JSON route or a JSON file containing the route array.
    source = Path(value)
    route = json.loads(source.read_text()) if source.is_file() else json.loads(value)
    if not isinstance(route, list) or not all(isinstance(reaction, str) for reaction in route):
        raise ValueError('route must be a JSON array of reaction-SMILES strings')
    return route


def main() -> None:
    # Parse one route, run its review, and write a JSON result to standard output.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product', required=True, help='target product SMILES')
    parser.add_argument('--route', required=True,
                        help='JSON array of reaction SMILES, or path to a JSON file containing one')
    parser.add_argument('--carcinogen', action='store_true', help='flag IARC carcinogens as violations')
    parser.add_argument('--pyrophoric', action='store_true', help='flag a pyrophoricity score of at least 1')
    parser.add_argument('--forbid', action='append', default=[], metavar='SMILES',
                        help='flag this exact route molecule; may be repeated')
    parser.add_argument('--cache-dir', type=Path, default=INITIAL_CACHE,
                        help='route-review cache directory')
    args = parser.parse_args()
    try:
        route = read_route(args.route)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(f'invalid --route: {error}')
    if not args.cache_dir.is_dir():
        parser.error(f'missing cache directory: {args.cache_dir}')

    os.environ['mmorf_CACHE_DIR'] = str(args.cache_dir)
    from mmorf.utils.route_review import format_route

    # format_route logs the route; reserve stdout for the JSON response.
    with contextlib.redirect_stdout(sys.stderr):
        review = format_route(route, args.product, use_iupac=False)
    molecules = route_molecules(route)
    violations: list[dict[str, object]] = []
    if args.carcinogen:
        matches = carcinogenic_molecules(molecules)
        if matches:
            violations.append({'constraint': 'carcinogen', 'molecules': matches})
    if args.pyrophoric and review['Maximum Pyrophoricity Score'] >= 1.0:
        violations.append({'constraint': 'pyrophoric', 'score': review['Maximum Pyrophoricity Score']})
    forbidden = sorted(molecules & set(args.forbid))
    if forbidden:
        violations.append({'constraint': 'forbid', 'molecules': forbidden})
    print(json.dumps({'route_review': review, 'constraint_violations': violations}, default=str))


if __name__ == '__main__':
    main()
