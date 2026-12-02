from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq


def get_pc_csv_columns(file_path: Path) -> list[str]:
    with file_path.open("r", encoding="utf-8") as file:
        raw_header = file.readline().strip()

    fixed_header = raw_header.replace("DiscountDLC count", "Discount,DLC count")
    return fixed_header.split(",")


def load_pc_games_csv(
    file_path: Path,
    ignored_columns: set[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    column_names = get_pc_csv_columns(file_path)
    ignored = ignored_columns or set()
    selected_columns = [col for col in column_names if col not in ignored]

    return pd.read_csv(
        file_path,
        skiprows=1,
        names=column_names,
        usecols=selected_columns,
        nrows=nrows,
        encoding="utf-8",
        low_memory=False,
        dtype_backend="pyarrow",
    )


def get_parquet_schema_info(file_path: Path) -> tuple[int, list[tuple[str, str]]]:
    parquet_file = pq.ParquetFile(file_path)
    row_count = parquet_file.metadata.num_rows
    columns = [
        (field.name, str(field.type))
        for field in parquet_file.schema_arrow
    ]
    return row_count, columns


def load_console_games_parquet(
    file_path: Path,
    columns: list[str] | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    if nrows is not None:
        parquet_file = pq.ParquetFile(file_path)
        batch = next(
            parquet_file.iter_batches(batch_size=nrows, columns=columns),
            None,
        )
        if batch is None:
            return pd.DataFrame()
        return batch.to_pandas(types_mapper=pd.ArrowDtype)

    return pd.read_parquet(
        file_path,
        engine="pyarrow",
        columns=columns,
        dtype_backend="pyarrow",
    )