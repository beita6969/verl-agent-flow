#!/bin/bash

# Training script for verl-agent with AFlow workflows
# This script trains an RL model to execute AFlow-generated workflows optimally

set -e

#==============================================================================
# Configuration
#==============================================================================

# Dataset and workflow settings
DATASET="${1:-GSM8K}"  # Default to GSM8K if not specified
WORKFLOW_ROUND="${2:-5}"  # Use workflow from AFlow optimization round 5
WORKFLOW_PATH="../../AFlow/workspace/${DATASET}/workflows/round_${WORKFLOW_ROUND}/graph.py"

# Model configuration
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
ACTOR_LR="5e-7"
CRITIC_LR="1e-6"

# Training configuration
TOTAL_EPOCHS="${TOTAL_EPOCHS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-512}"
MAX_STEPS="${MAX_STEPS:-10}"
ROLLOUT_N="${ROLLOUT_N:-8}"  # Group size for GiGPO

# Algorithm configuration
ALGORITHM="${ALGORITHM:-gigpo}"  # gigpo, grpo, or ppo
GIGPO_MODE="${GIGPO_MODE:-mean_std_norm}"

# Output configuration
OUTPUT_DIR="./output/aflow_workflow_${DATASET}_${ALGORITHM}"
EXPERIMENT_NAME="${DATASET}_workflow_round${WORKFLOW_ROUND}_${ALGORITHM}"

# Data paths
DATA_DIR="./data/aflow/${DATASET}"
TRAIN_DATA="${DATA_DIR}/train.parquet"
VAL_DATA="${DATA_DIR}/test.parquet"

#==============================================================================
# Preparation
#==============================================================================

echo "=========================================="
echo "AFlow Workflow Training with verl-agent"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Dataset: ${DATASET}"
echo "  Workflow: Round ${WORKFLOW_ROUND}"
echo "  Model: ${MODEL_PATH}"
echo "  Algorithm: ${ALGORITHM}"
echo "  Output: ${OUTPUT_DIR}"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Check if workflow exists
if [ ! -f "${WORKFLOW_PATH}" ]; then
    echo "Warning: Workflow not found at ${WORKFLOW_PATH}"
    echo "Creating placeholder workflow..."
    mkdir -p "$(dirname "${WORKFLOW_PATH}")"
    cat > "${WORKFLOW_PATH}" << 'EOF'
from scripts.workflow import Workflow

class GSM8KWorkflow(Workflow):
    """Placeholder workflow for GSM8K"""
    def __init__(self, name, llm_config, dataset):
        super().__init__(name, llm_config, dataset)

    async def __call__(self, problem: str):
        # Simple generate-review-revise workflow
        result = await self.generate(problem)
        reviewed = await self.review(result)
        final = await self.revise(reviewed)
        return final
EOF
fi

# Prepare data if not exists
if [ ! -f "${TRAIN_DATA}" ]; then
    echo "Preparing data..."
    python -m integration.aflow_verl_integration.prepare_workflow_data \
        --dataset "${DATASET}" \
        --split train \
        --output "${TRAIN_DATA}"

    python -m integration.aflow_verl_integration.prepare_workflow_data \
        --dataset "${DATASET}" \
        --split test \
        --output "${VAL_DATA}"
fi

#==============================================================================
# Training
#==============================================================================

echo ""
echo "Starting training..."
echo ""

# Set Python path to include integration modules
export PYTHONPATH="${PYTHONPATH}:$(pwd):$(pwd)/verl-agent:$(pwd)/AFlow:$(pwd)/integration"

# Run training with verl-agent
python -m verl.trainer.main_ppo \
    --config-name aflow_workflow \
    algorithm.adv_estimator="${ALGORITHM}" \
    algorithm.gigpo.mode="${GIGPO_MODE}" \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.group_size="${ROLLOUT_N}" \
    \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.val_batch_size="${VAL_BATCH_SIZE}" \
    \
    env.env_name="aflow_workflow" \
    env.dataset_name="${DATASET}" \
    env.workflow_path="${WORKFLOW_PATH}" \
    env.max_steps="${MAX_STEPS}" \
    env.rollout.n="${ROLLOUT_N}" \
    \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
    \
    critic.model.path="${MODEL_PATH}" \
    critic.optim.lr="${CRITIC_LR}" \
    \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    trainer.project_name="aflow-verl-integration" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    \
    "$@"

#==============================================================================
# Completion
#==============================================================================

echo ""
echo "=========================================="
echo "Training Complete!"
echo "=========================================="
echo ""
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "To evaluate the trained model:"
echo "  ./examples/eval_aflow_workflow.sh ${OUTPUT_DIR}/checkpoints/final ${DATASET}"
echo ""
