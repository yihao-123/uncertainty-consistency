<h1 style="text-align: center;">Learn More with Less: Uncertainty Consistency Guided Query Selection for RLVR</h1>

## Abstract

Large Language Models (LLMs) have recently improved mathematical reasoning
through Reinforcement Learning with Verifiable Reward (RLVR). However, ex-
isting RLVR algorithms require large query budgets, making annotation costly.
We investigate whether fewer but more informative queries can yield similar or
superior performance, introducing active learning (AL) into RLVR. We identify
that classic AL sampling strategies fail to outperform random selection in this
setting, due to ignoring task objective uncertainty—the true probability of a cor-
rect answer—when selecting by model uncertainty alone. This work proposes an
uncertainty consistency metric to evaluate how well model uncertainty aligns
with the task objective uncertainty. In the offline setting, this alignment is mea-
sured using the Point-Biserial Correlation Coefficient (PBC). For online training,
because of limited sampling and dynamically shifting output distributions, PBC
estimation is difficult. Therefore, we introduce a new online variant, computed
from normalized advantage and model uncertainty. Theoretically, we prove that
online variant is strictly negatively correlated with offline PBC and supports op-
timal sample selection. Experiments show our method consistently outperforms
random and classic AL baselines, achieving full-dataset performance while train-
ing on only 30% of the data, effectively reducing the cost of RLVR for reasoning
tasks.
<!-- ## Paper Link:
[https://arxiv.org/pdf/2509.04027](https://arxiv.org/pdf/2509.04027) -->

## Quickstart

### Installation
#### 1. Verl Installation

Please refer to [Verl](https://github.com/volcengine/verl?tab=readme-ov-file) "Getting Started".

##### 2. Other requirements Installation
```
pip install swanlab

```

##### 3. Update Configuration and run 

* OFFLINE

Update Configuration in scripts/offline_rpb.sh
```
model_path_dict['qwen2.5-7b']="Qwen_Qwen2.5-7B" # model hf checkpoint
model_name='qwen2.5-7b'
dataset_name='gsm8k'
```

Run inference and RL training in offline setting
```
cd scripts
bash offline_rpb.sh

```

* ONLINE
  
Update Configuration in verl/my_scripts/offline_rpb.sh
```
model_path_dict['qwen2.5-7b']="Qwen_Qwen2.5-7B" # model hf checkpoint
data_file_dir='data'
checkpoint_save_path='checkpoints'
model_name='qwen2.5-7b'
dataset_name='math'
algo_names='grpo'
hard_sampling_ratio=0.3
al_type='hard_with_tau_nonzero_adv'
al_tau=0.5
```
Run RL training in online setting
```
cd verl
bash my_scripts/online_rpb.sh

```
<!-- ## Citation
If you find the paper helpful, please cite:
@article{gan2025cotsapce,
  title   = {COT-SPACE: A THEORETICAL FRAMEWORK FOR INTERNAL SLOW-THINKING VIA REINFORCEMENT LEARNING},
  author  = {Zeyu Gan, Hao Yi, Yong Liu},
  year    = {2025},
  journal = {arXiv preprint arXiv: 2509.04027}
} -->
