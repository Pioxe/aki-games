from pathlib import Path
import sys

MERGE_DIR = Path(__file__).resolve().parent
ANALYZE_ROOT_DIR = MERGE_DIR.parent

for path_entry in (str(MERGE_DIR), str(ANALYZE_ROOT_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from analyze_file import load_console_games_parquet, load_pc_games_csv
from config import (
    CONSOLE_PARQUET_PATH,
    CONSOLE_SELECTED_COLUMNS,
    PC_CSV_PATH,
    PC_SELECTED_COLUMNS,
)
from dataset_cleaners import clean_rawg_games, clean_steam_games
from inspector import print_dataframe_overview
from merge_config import MERGED_PARQUET_PATH
from merger import (
    build_final_dataframe,
    match_and_merge_datasets,
    save_merged_parquet,
)


def print_merge_summary(
    raw_steam_count: int,
    clean_steam_count: int,
    raw_rawg_count: int,
    clean_rawg_count: int,
    merged_df_sources: dict[str, int],
) -> None:
    print("\n=== Podsumowanie czyszczenia i scalania ===", flush=True)
    print(f"Steam: {raw_steam_count} -> {clean_steam_count} czystych unikalnych gier", flush=True)
    print(f"RAWG:  {raw_rawg_count} -> {clean_rawg_count} czystych unikalnych gier", flush=True)
    print(f"Merged (obecne w obu bazach): {merged_df_sources.get('merged', 0)}", flush=True)
    print(f"Steam only:                   {merged_df_sources.get('steam_only', 0)}", flush=True)
    print(f"RAWG only:                    {merged_df_sources.get('rawg_only', 0)}", flush=True)


def run_merge_pipeline() -> None:
    raw_steam = load_pc_games_csv(
        file_path=PC_CSV_PATH,
        selected_columns=PC_SELECTED_COLUMNS,
    )
    raw_rawg = load_console_games_parquet(
        file_path=CONSOLE_PARQUET_PATH,
        columns=CONSOLE_SELECTED_COLUMNS,
    )

    clean_steam = clean_steam_games(raw_steam)
    clean_rawg = clean_rawg_games(raw_rawg)

    merged_records = match_and_merge_datasets(clean_steam, clean_rawg)
    final_df = build_final_dataframe(merged_records)

    source_counts = {
        str(key): int(val)
        for key, val in final_df["source"].value_counts().items()
    }
    print_merge_summary(
        raw_steam_count=len(raw_steam),
        clean_steam_count=len(clean_steam),
        raw_rawg_count=len(raw_rawg),
        clean_rawg_count=len(clean_rawg),
        merged_df_sources=source_counts,
    )
    print_dataframe_overview("Merged Games Dataset", final_df)

    save_merged_parquet(final_df, MERGED_PARQUET_PATH)
    print(f"\nZapisano plik wynikowy: {MERGED_PARQUET_PATH}", flush=True)


if __name__ == "__main__":
    run_merge_pipeline()