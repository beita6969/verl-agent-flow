#!/bin/bash
# verl-agent + AFlow RL Training - SINGLE GPU A100 VERSION
# 移除所有分布式训练代码

set -e

echo "=========================================="
echo "verl-agent + AFlow 单GPU训练"
echo "硬件: 单张 A100 80GB"
echo "=========================================="
echo ""

cd /root
source /root/data_pipeline_test/setup_env.sh

# 强制单GPU环境变量
export CUDA_VISIBLE_DEVICES=0
export MASTER_ADDR=localhost
export MASTER_PORT=29500
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1

# 禁用PyTorch分布式后端初始化
export TORCH_DISTRIBUTED_DEBUG=OFF

# 禁用Flash Attention (兼容性问题)
export DISABLE_FLASH_ATTN=1
export USE_FLASH_ATTENTION=0
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export ATTN_IMPLEMENTATION=eager

export PYTHONPATH="/root/integration:/root/AFlow:/root/verl-agent:/root/AgentFlow:${PYTHONPATH}"

WORKFLOW_PATH="/root/gsm8k_workflow.py"
TRAIN_DATA="/root/data_pipeline_test/data/mixed/recommended_mixture_train.parquet"
VAL_DATA="/root/data_pipeline_test/data/mixed/recommended_mixture_val.parquet"
OUTPUT_DIR="/root/data_pipeline_test/checkpoints/aflow_single_gpu"
LOG_FILE="/root/training_single_gpu.log"

echo "配置："
echo "  Workflow: ${WORKFLOW_PATH}"
echo "  训练集: 7,107 samples"
echo "  验证集: 374 samples"
echo "  输出: ${OUTPUT_DIR}"
echo "  日志: ${LOG_FILE}"
echo ""

mkdir -p "${OUTPUT_DIR}"

echo "=== 启动单GPU训练 ==="
echo ""

# 使用 python3 直接运行，不使用 torchrun
python3 -u -m verl.trainer.main_ppo \
    env.env_name="aflow_workflow" \
    +env.dataset_name="GSM8K" \
    +env.workflow_path="${WORKFLOW_PATH}" \
    env.max_steps=10 \
    env.rollout.n=8 \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size=64 \
    data.tokenizer="Qwen/Qwen2.5-7B-Instruct" \
    actor_rollout_ref.model.path="Qwen/Qwen2.5-7B-Instruct" \
    actor_rollout_ref.model.attn_implementation="eager" \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size=4 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    critic.model.path="Qwen/Qwen2.5-7B-Instruct" \
    critic.model.attn_implementation="eager" \
    critic.ppo_mini_batch_size=16 \
    critic.ppo_micro_batch_size=4 \
    critic.optim.lr=1e-6 \
    algorithm.adv_estimator="gigpo" \
    algorithm.gigpo.mode="mean_norm" \
    algorithm.gigpo.step_advantage_w=1.0 \
    trainer.total_epochs=5 \
    trainer.n_gpus_per_node=1 \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    trainer.project_name="verl_aflow_single_gpu" \
    trainer.experiment_name="gsm8k_a100_single" \
    trainer.save_freq=2 \
    trainer.test_freq=1 \
    2>&1 | tee "${LOG_FILE}"

echo ""
echo "=========================================="
echo "训练完成!"
echo "Checkpoints: ${OUTPUT_DIR}"
echo "日志: ${LOG_FILE}"
echo "=========================================="
