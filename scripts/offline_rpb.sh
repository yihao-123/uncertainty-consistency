set -x

declare -A model_path_dict


model_path_dict['qwen2.5-7b']="Qwen_Qwen2.5-7B" # model hf checkpoint




data_dir='data'

### offline inference
model_name='qwen2.5-7b'
dataset_name='gsm8k'

python inference-tranditional-al-rl.py \
    --model_path "$model_path_dict[$model_name]" \
    --model_name "$model_name" \
    --dataset_name "$dataset_name"


### r_{pb} query selection
ratio=30
python ppl_acc_pbc.py \
    --data_dir $data_dir \
    --model_name $model_name \
    --dataset_name $dataset_name \
    --ratio $ratio

### RL training

project_name='uncertainty-consistency'
experiment_name='rpb_offline'
algo_name='grpo' ## support rloo,reinforce_plus_plus,reinforce_plus_plus_baseline,rloo
max_prompt_length=512
max_response_length=2048
val_files='["${data_dir}/gsm8k/test.parquet","${data_dir}/math/test.parquet"]'
checkpoint_save_path='checkpoints'

training_input_file="${data_dir}/${dataset_name}_${model_name}_bottom_${ratio}pct_pbc.parquet"
cd verl/my_scripts

bash GRPO.sh \
    $training_input_file \
    $model_path_dict[$model_name] 
    $project_name \
    $experiment_name \
    $algo_name \
    $max_prompt_length \
    $max_response_length \
    $checkpoint_save_path \
    $val_files