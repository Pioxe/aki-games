print("libraries", flush=True)

from analyze_file import (
    get_parquet_schema_info,
    load_console_games_parquet,
    load_pc_games_csv,
)
from config import (
    CONSOLE_PARQUET_PATH,
    PC_CSV_PATH,
    PC_SELECTED_COLUMNS,
    CONSOLE_SELECTED_COLUMNS
)
from inspector import (
    print_dataframe_overview,
    print_parquet_overview,
)


def run_inspection() -> None:
    print("Loading gamesPC CSV", flush=True)
    pc_games = load_pc_games_csv(
        file_path=PC_CSV_PATH,
        selected_columns=PC_SELECTED_COLUMNS,
    )
    print_dataframe_overview("PC Games (Steam)", pc_games)

    print("\nReading gamesConsole schema Parquet", flush=True)
    # row_count, schema_columns = get_parquet_schema_info(CONSOLE_PARQUET_PATH)
    # console_games = load_console_games_parquet(
    #     file_path=CONSOLE_PARQUET_PATH,
    #     columns=CONSOLE_SELECTED_COLUMNS,
    # )
    # print_parquet_overview(
    #     title="Console Games Parquet - schema i sample row",
    #     row_count=row_count,
    #     schema_columns=schema_columns,
    #     sample_df=console_games,
    # )
    print("\nLoading gamesConsole Parquet", flush=True)
    console_games = load_console_games_parquet(
        file_path=CONSOLE_PARQUET_PATH,
        columns=CONSOLE_SELECTED_COLUMNS,
    )
    print_dataframe_overview("Console Games Parquet", console_games)
    print("\nend", flush=True)


if __name__ == "__main__":
    run_inspection()