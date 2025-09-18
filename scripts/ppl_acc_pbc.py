import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import argparse
from scipy import stats   # SciPy ≥1.9 has built-in pointbiserialr
"""
python ppl_acc_pbc.py \
    --data_dir data \
    --model_name qwen2.5-7b \
    --dataset_name math \
    --ratio 30

"""
def parse_args():
    parser = argparse.ArgumentParser(description="Select top/bottom samples based on point-biserial correlation.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Root directory of the dataset."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen2.5-7b",
        help="Model name used for generating results."
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="math",
        help="Name of the dataset."
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=50,
        help="Sampling ratio (percentage) for selecting samples."
    )
    return parser.parse_args()

def point_biserial_corr(x, y):
    """
    Compute the point-biserial correlation coefficient.

    Parameters
    ----------
    x : 1-D array-like
        Continuous variable.
    y : 1-D array-like (contains only 0 and 1)
        Binary variable.
    
    Returns
    -------
    r : float
        Point-biserial correlation coefficient.
    p : float
        Two-tailed p-value testing the null hypothesis that r equals 0.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    if not np.array_equal(np.unique(y), [0, 1]):
        print(y)
        raise ValueError("y must contain only 0 and 1.")
    r, p = stats.pointbiserialr(y, x)
    return r, p

if __name__ == "__main__":
    args = parse_args()
    data_dir = args.data_dir
    model_name = args.model_name
    dataset_name = args.dataset_name
    ratio = args.ratio
    sampling_ratio = ratio / 100

    original_json_path = f"{data_dir}/results_summary_{model_name}-{dataset_name}-train_traditional.jsonl"
    with open(original_json_path, 'r') as f:
        dics = [json.loads(line) for line in f.readlines()]

    ppl_mean = np.array([dic['ppl_mean'] for dic in dics])
    response_margin_mean = np.array([dic['response_margin_mean'] for dic in dics])
    entropy_mean = np.array([dic['entropy_mean'] for dic in dics])
    acc_mean = np.array([dic['acc_mean'] for dic in dics])

    pbc_lst, p_values, keep_idx = [], [], []
    epi = 0.1
    N = 64
    for idx, dic in enumerate(dics):
        acc_lst = dic['acc_lst']
        ppl_lst = dic['ppl_lst']
        # Keep only those samples where accuracy is neither too high nor too low
        if sum(acc_lst) > int(epi * N) and sum(acc_lst) < ((1 - epi) * N):
            pbc, p_value = point_biserial_corr(ppl_lst, acc_lst)
            pbc_lst.append(pbc.item())
            p_values.append(p_value.item())
            keep_idx.append(idx)

    pbc_arr = np.array(pbc_lst)
    keep_idx = np.array(keep_idx)
    p_values = np.array(p_values)

    remain_N = len(pbc_lst)
    origin_N = len(ppl_mean)
    k = int(np.round(origin_N * sampling_ratio))  # Number of samples to keep

    # Select indices of top / bottom k
    top_idx = keep_idx[np.array(pbc_arr.argsort())[-k:][::-1]]
    bottom_idx = keep_idx[np.array(pbc_arr.argsort())[:k]]

    # Read parquet file and save results
    parquet_path = f"{data_dir}/{dataset_name}/train.parquet"
    top_output_path = f"{data_dir}/{dataset_name}_{model_name}_top_{ratio}pct_pbc.parquet"
    bottom_output_path = f"{data_dir}/{dataset_name}_{model_name}_bottom_{ratio}pct_pbc.parquet"

    original_table = pq.read_table(parquet_path)
    bottom_filtered_table = original_table.take(bottom_idx)

    print(f"Selected {bottom_filtered_table.num_rows} rows based on indices (bottom group).")
    pq.write_table(bottom_filtered_table, bottom_output_path)
    print(f"Success! Filtered data has been saved to: {bottom_output_path}")
