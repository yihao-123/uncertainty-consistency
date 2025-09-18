import torch
import numpy as np
import pyarrow.parquet as pq
from vllm import LLM, SamplingParams
from torch.nn.functional import log_softmax, softmax
import math
from scipy.stats import entropy
from tqdm import tqdm
from transformers import AutoTokenizer
from math_eval import extract_boxed_answer, compare_math_answers, extract_solution, compare_gsm8k_answers
import json
import argparse

def apply_chat_template(prompts):
    ret = []
    for p in prompts:
        text = tokenizer.apply_chat_template(
            p,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False  # Switch between thinking and non-thinking modes. Default: True
        )
        ret.append(text)
    return ret

def parse_args():
    parser = argparse.ArgumentParser(
        description="Example script to accept model & dataset paths."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="Meta-Llama-3.1-8B-Instruct",
        help="Path to the local HF model directory or checkpoint."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama-3.1-8b-instruct",
        help="Short name / display name of the model."
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="aops_forum",
        help="Name or path of the dataset to use."
    )
    parser.add_argument(
        "--tp",
        type=int,
        default=4,
        help="tensor_parallel_size for vLLM."
    )
    return parser.parse_args()

def get_logits(responses, N):
    ret = np.zeros((len(responses), N))
    dic_lst = []
    for i, response in enumerate(responses):
        dic_lst.append(get_detailed_info(response))
        values = list(response.values())
        values = sorted(values, key=lambda x: x.rank)
        for t, value in enumerate(values):
            if t >= N:
                break
            ret[i][t] = np.exp(value.logprob)
    return ret, dic_lst

def get_token_logps(logits):
    return np.log(np.max(logits, axis=1))

def get_ppl(logps):
    mean_logps = logps.mean()
    ppl = np.exp(-mean_logps)
    return ppl.item()

def get_margin_score(logits):
    whole_logps = torch.log_softmax(torch.tensor(logits), dim=1)
    whole_logps_top2 = torch.topk(whole_logps, 2, dim=1).values
    margin_score = (torch.exp(whole_logps_top2[:, 0]) - torch.exp(whole_logps_top2[:, 1])).mean()
    return margin_score.item()

def get_entropy(logits):
    whole_logps = torch.log_softmax(torch.tensor(logits), dim=1)
    whole_ps = torch.exp(whole_logps)
    entropy_val = -(whole_ps * whole_logps).sum(1).mean()
    return entropy_val.item()

def decrete_metric(metric):
    if not isinstance(metric, np.ndarray):
        metric = np.array(metric)
    metric = (metric > metric.mean()).astype(int)
    return metric

def get_detailed_info(response):
    """
    Example:
    {1249: Logprob(logprob=-0.7366, rank=1, decoded_token='To'), 
     10061: Logprob(logprob=-2.8616, rank=2, decoded_token='Let'),
     ...}
    """
    dic = {}
    for ids, logprob in response.items():
        dic[ids] = {
            "logprob": logprob.logprob,
            "rank": logprob.rank,
            "decoded_token": logprob.decoded_token
        }
    return dic

if __name__ == "__main__":
    data_dir = 'data'
    args = parse_args()
    model_path   = args.model_path
    model_name   = args.model_name
    dataset_name = args.dataset_name

    # 1. Load model
    llm = LLM(model=model_path, dtype="auto", tensor_parallel_size=args.tp,
              gpu_memory_utilization=0.95, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 2. Load data
    table = pq.read_table(f'{data_dir}/{dataset_name}/train.parquet')
    prompts = table['prompt'].to_pylist()
    reward_model = table['reward_model'].to_pylist()
    answers = [elem["ground_truth"] for elem in reward_model]

    prompts = apply_chat_template(prompts)

    # 3. Set sampling parameters
    N = 64  # Number of inference runs per prompt (can be adjusted)
    sampling_params = SamplingParams(
        temperature=0.7,          # Temperature for sampling (can be tuned)
        n=N,                      # Number of generated responses per prompt
        top_p=0.95,
        max_tokens=2048,
        logprobs=5
    )

    batch_size = 32
    results_summary = []

    # Efficient inference
    prompts_test = prompts  # For debug mode; replace with actual prompts if needed
    cnt = 0
    f = open(f"{data_dir}/results_summary_{model_name}-{dataset_name}-train_traditional.jsonl", 'w')

    for batch_start in tqdm(range(0, len(prompts_test), batch_size)):  # Batch processing
        batch_prompts = prompts[batch_start:min(batch_start + batch_size, len(prompts_test))]
        outputs = llm.generate(batch_prompts, sampling_params)
        # outputs: List[List[Response]] (outer list: batch; inner list: N samples per prompt)
        for i, responses in enumerate(outputs):
            # N responses for the ith prompt
            batch_ppls = []
            batch_entropies = []
            batch_margin = []
            acc_lst = []
            for resp in responses.outputs:  # Each response: RequestOutput
                # token_logprobs: List[List[float]] for all generated tokens
                logits = resp.logprobs  # List[float], only for newly generated tokens
                text = resp.text
                acc = compare_math_answers(text, answers[cnt])
                acc_lst.append(acc)
                logits, _ = get_logits(logits, 5)
                logps = get_token_logps(logits)
                ppl = get_ppl(logps)
                margin_score = get_margin_score(logits)
                entropy_val = get_entropy(logits)
                batch_ppls.append(ppl)
                batch_entropies.append(entropy_val)
                batch_margin.append(margin_score)

            ppls_numpy = decrete_metric(batch_ppls)
            margin_numpy = decrete_metric(batch_margin)
            entropies_numpy = decrete_metric(batch_entropies)
            acc_numpy = np.array(acc_lst)

            # Statistics
            d = {
                "prompt": batch_prompts[i],
                "ppl_lst": batch_ppls,
                "margin_lst": batch_margin,
                "entropy_lst": batch_entropies,
                "ppl_max": np.nanmax(batch_ppls).item(),
                "ppl_mean": np.nanmean(batch_ppls).item(),
                "response_margin_min": np.nanmin(batch_margin).item(),
                "response_margin_mean": np.nanmean(batch_margin).item(),
                "entropy_max": np.nanmax(batch_entropies).item(),
                "entropy_mean": np.nanmean(batch_entropies).item(),
                "num_responses": len(responses.outputs),
                "acc_mean": np.mean(acc_lst).item(),
                "acc_lst": acc_lst,
            }
            f.write(json.dumps(d, ensure_ascii=False) + '\n')
            cnt += 1

    f.close()
