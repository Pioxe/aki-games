print("libraries", flush=True)

from analyze.analyze_file import (
    get_parquet_schema_info,
    load_console_games_parquet,
    load_pc_games_csv,
)
from analyze.config import (
    CONSOLE_PARQUET_PATH,
    PC_CSV_PATH,
    PC_IGNORED_COLUMNS,
)
from analyze.inspector import (
    print_dataframe_overview,
    print_parquet_overview,
)


def run_inspection() -> None:
    print("Loading gamesPC CSV", flush=True)
    pc_games = load_pc_games_csv(
        file_path=PC_CSV_PATH,
        ignored_columns=PC_IGNORED_COLUMNS,
    )
    print_dataframe_overview("PC Games Steam", pc_games)

    print("\nReading gamesConsole schema Parquet", flush=True)
    row_count, schema_columns = get_parquet_schema_info(CONSOLE_PARQUET_PATH)
    console_sample = load_console_games_parquet(
        file_path=CONSOLE_PARQUET_PATH,
        nrows=5,
    )
    print_parquet_overview(
        title="Console Games Parquet - schema i sample row",
        row_count=row_count,
        schema_columns=schema_columns,
        sample_df=console_sample,
    )
    print("\nend", flush=True)


if __name__ == "__main__":
    run_inspection()