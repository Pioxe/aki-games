from pathlib import Path
import sys
import pandas as pd

MERGE_DIR = Path(__file__).resolve().parent
ANALYZE_ROOT_DIR = MERGE_DIR.parent

for path_entry in (str(MERGE_DIR), str(ANALYZE_ROOT_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from merge_config import MERGED_PARQUET_PATH
from parquet_profiler import (
    check_uniqueness_and_constraints,
    extract_pipe_token_frequencies,
    extract_scalar_distributions,
    summarize_numeric_columns,
    summarize_popularity_by_source,
    summarize_schema_and_nulls,
)

SCALAR_COLUMNS = [
    "source",
    "age_rating",
    "release_decade",
    "is_part_of_series",
    "is_free_to_play",
]

NUMERIC_COLUMNS = [
    "release_year",
    "series_games_count",
    "metacritic_score",
    "user_rating",
    "steam_positive",
    "steam_negative",
    "rawg_added",
    "playtime_hours",
    "price_usd",
    "popularity_score",
]


def run_parquet_inspection() -> None:
    df = pd.read_parquet(MERGED_PARQUET_PATH, engine="pyarrow")

    schema_summary = summarize_schema_and_nulls(df, MERGED_PARQUET_PATH)
    print("=== 1. SCHEMAT, ROZMIAR I BRAKI DANYCH ===", flush=True)
    print(
        f"Wiersze: {schema_summary['total_rows']} | Kolumny: {schema_summary['total_columns']} | "
        f"Dysk: {schema_summary['disk_mb']} MB | RAM: {schema_summary['ram_mb']} MB",
        flush=True,
    )
    for col_info in schema_summary["columns"]:
        print(f"  {col_info}", flush=True)

    print("\n=== 2. UNIKALNOSC KLUCZY I WIEZY INTEGRALNOSCI ===", flush=True)
    constraints = check_uniqueness_and_constraints(df)
    for key, val in constraints.items():
        print(f"  {key}: {val}", flush=True)

    print("\n=== 3. UNIKALNE WARTOSCI KOLUMN KATEGORYCZNYCH I LOGICZNYCH ===", flush=True)
    scalars = extract_scalar_distributions(df, SCALAR_COLUMNS)
    for col_name, dist in scalars.items():
        print(f"  [{col_name}] ({len(dist)} wartosci): {dist}", flush=True)

    print("\n=== 4. UNIKALNE TOKENY W KOLUMNACH LISTOWYCH (SEPARATOR '|') ===", flush=True)
    for col_name, top_limit in (
        ("platform_families", None),
        ("game_modes", None),
        ("genres", None),
        ("platforms", None),
        ("tags", 60),
        ("developers", 25),
        ("publishers", 25),
    ):
        token_info = extract_pipe_token_frequencies(df, col_name, top_n=top_limit)
        print(
            f"  [{col_name}] niepuste wiersze: {token_info['non_null_rows']} | "
            f"unikalne wartosci: {token_info['total_unique_tokens']}",
            flush=True,
        )
        print(f"    {token_info['items']}", flush=True)

    print("\n=== 5. ZAKRESY I KWANTYLE KOLUMN LICZBOWYCH ===", flush=True)
    for num_info in summarize_numeric_columns(df, NUMERIC_COLUMNS):
        print(f"  {num_info}", flush=True)

    print("\n=== 6. ROZKLAD POPULARITY_SCORE WG ZRODLA ===", flush=True)
    for pop_info in summarize_popularity_by_source(df):
        print(f"  {pop_info}", flush=True)


if __name__ == "__main__":
    run_parquet_inspection()
    