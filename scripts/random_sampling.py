import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
import argparse
"""
python sample_random.py \
    --dataset_name math \
    --ratio 10 \
    --data_dir data
    
"""
def parse_args():
    parser = argparse.ArgumentParser(description="Randomly sample a fraction of a parquet dataset.")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="math",
        help="Name of the dataset (subfolder under data_dir)."
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=50,
        help="Sampling ratio (percentage) to select from the dataset."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Root data directory containing the dataset."
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    dataset_name = args.dataset_name
    ratio = args.ratio
    data_dir = args.data_dir

    # Load the parquet dataset
    df = pd.read_parquet(f"{data_dir}/{dataset_name}/train.parquet")

    # Randomly sample fraction
    df_sample = df.sample(frac=ratio / 100, random_state=42)

    # Save as plain parquet
    df_sample.to_parquet(f"train_{ratio}pct.parquet", index=False)

    # Save as snappy-compressed parquet to the target directory
    table = pa.Table.from_pandas(df_sample, preserve_index=False)
    pq.write_table(
        table,
        f"{data_dir}/{dataset_name}_train_{ratio}pct_random.parquet",
        compression="snappy",
    )

    print(f"Sampled {len(df_sample)} rows ({ratio}%) from {dataset_name} and saved to parquet.")
