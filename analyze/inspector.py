import pandas as pd


def calculate_memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / (1024 ** 2)


def format_cell_value(value: object, max_length: int = 75) -> str:
    if pd.isna(value):
        return "<BRAK>"
    text = str(value).replace("\n", " ").replace("\r", " ").strip()
    if len(text) > max_length:
        return f"{text[:max_length]}..."
    return text


def print_sample_rows(df: pd.DataFrame, rows: int = 3) -> None:
    sample = df.head(rows)
    col_width = max((len(str(col)) for col in df.columns), default=15) + 2

    for row_index, (_, row) in enumerate(sample.iterrows(), start=1):
        print(f"\n--- Wiersz {row_index} ---", flush=True)
        for col_name, value in row.items():
            label = str(col_name).ljust(col_width)
            formatted_value = format_cell_value(value)
            print(f"  {label} | {formatted_value}", flush=True)


def print_parquet_overview(
    title: str,
    row_count: int,
    schema_columns: list[tuple[str, str]],
    sample_df: pd.DataFrame,
) -> None:
    print(f"\n=== {title} ===", flush=True)
    print(f"Liczba wierszy: {row_count}", flush=True)
    print(f"Liczba kolumn: {len(schema_columns)}", flush=True)
    for col_name, col_type in schema_columns:
        print(f"  - {col_name}: {col_type}", flush=True)
    print("\nPrzykładowe wiersze:", flush=True)
    print_sample_rows(sample_df)


def print_dataframe_overview(title: str, df: pd.DataFrame) -> None:
    memory_mb = calculate_memory_mb(df)
    print(f"\n=== {title} ===", flush=True)
    print(f"Wymiary: {df.shape[0]} wierszy x {df.shape[1]} kolumn", flush=True)
    print(f"Zużycie RAM: {memory_mb:.2f} MB", flush=True)
    for col_name, dtype in df.dtypes.items():
        null_count = int(df[col_name].isna().sum())
        print(f"  - {col_name} ({dtype}) | braki: {null_count}", flush=True)
    print("\nPrzykładowe wiersze:", flush=True)
    print_sample_rows(df, rows=3)