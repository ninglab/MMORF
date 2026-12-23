# Main-table reproducibility

`build_tables_from_route_reviews.py` is the single Markdown generator for the
HCMO and SCMO main tables. It leverages pre-computed route reviews and a
shared cache at `caches/initial` for efficiency.

Run from the repository root:

```bash
python -m scripts.reproducibility.build_tables_from_route_reviews --only main
```
