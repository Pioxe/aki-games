import pandas as pd


def calculate_memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / (1024 ** 2)


def print_parquet_overview(
    title: str,
    row_count: int,
    schema_columns: list[tuple[str, str]],
    sample_df: pd.DataFrame,
) -> None:
    print(f"\n--- {title} ---", flush=True)
    print(f"number of rows: {row_count}", flush=True)
    print(f"number of columns: {len(schema_columns)}", flush=True)
    for col_name, col_type in schema_columns:
        print(f"  - {col_name}: {col_type}", flush=True)
    print("\neg rows:", flush=True)
    print(sample_df.head(), flush=True)


def print_dataframe_overview(title: str, df: pd.DataFrame) -> None:
    memory_mb = calculate_memory_mb(df)
    print(f"\n--- {title} ---", flush=True)
    print(f"x*y: {df.shape[0]} rows x {df.shape[1]} columns", flush=True)
    print(f"RAM usage: {memory_mb:.2f} MB", flush=True)
    for col_name, dtype in df.dtypes.items():
        null_count = int(df[col_name].isna().sum())
        print(f"  - {col_name} ({dtype}) | missing: {null_count}", flush=True)
    print("\neg rows:", flush=True)
    print(df.head(), flush=True)