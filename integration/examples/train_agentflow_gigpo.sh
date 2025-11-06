#!/bin/bash

# Training script for AgentFlow with GiGPO upgrade
# Upgrades AgentFlow from GRPO to GiGPO for better credit assignment

set -e

#==============================================================================
# Configuration
#==============================================================================

# Task configuration
TASK="${1:-HumanEval}"  # Default task
MODE="${2:-gigpo}"  # gigpo or grpo (for comparison)

# Model configuration
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"

# Training configuration
TOTAL_EPOCHS="${TOTAL_EPOCHS:-100}"
GROUP_SIZE="${GROUP_SIZE:-8}"
MAX_STEPS="${MAX_STEPS:-10}"

# Output configuration
OUTPUT_DIR="./output/agentflow_${MODE}_${TASK}"
EXPERIMENT_NAME="agentflow_${MODE}_${TASK}"

# Config file
CONFIG_FILE="./configs/agentflow_${MODE}.yaml"

#==============================================================================
# Preparation
#==============================================================================

echo "=========================================="
echo "AgentFlow Training with ${MODE^^}"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Task: ${TASK}"
echo "  Mode: ${MODE}"
echo "  Model: ${MODEL_PATH}"
echo "  Group Size: ${GROUP_SIZE}"
echo "  Output: ${OUTPUT_DIR}"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"
mkdir -p "./configs"

# Generate configuration file
echo "Generating ${MODE} configuration..."

if [ "${MODE}" = "gigpo" ]; then
    python -m integration.agentflow_upgrade.gigpo_config \
        --mode create \
        --output "${CONFIG_FILE}" \
        --model "${MODEL_PATH}" \
        --group-size "${GROUP_SIZE}" \
        --epochs "${TOTAL_EPOCHS}"
elif [ "${MODE}" = "grpo" ]; then
    python -m integration.agentflow_upgrade.gigpo_config \
        --mode create \
        --output "${CONFIG_FILE}" \
        --model "${MODEL_PATH}" \
        --group-size "${GROUP_SIZE}" \
        --epochs "${TOTAL_EPOCHS}"

    # Modify to use GRPO
    python -c "
import yaml
with open('${CONFIG_FILE}', 'r') as f:
    config = yaml.safe_load(f)
config['algorithm']['adv_estimator'] = 'grpo'
config['algorithm']['grpo'] = {'group_size': ${GROUP_SIZE}}
with open('${CONFIG_FILE}', 'w') as f:
    yaml.dump(config, f, default_flow_style=False, indent=2)
"
else
    echo "Error: Unknown mode '${MODE}'. Use 'gigpo' or 'grpo'."
    exit 1
fi

echo "Configuration saved to: ${CONFIG_FILE}"
echo ""

#==============================================================================
# Training
#==============================================================================

echo "Starting training..."
echo ""

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd):$(pwd)/AgentFlow:$(pwd)/verl-agent:$(pwd)/integration"

# Check if AgentFlow is available
if [ ! -d "AgentFlow" ]; then
    echo "Error: AgentFlow directory not found."
    echo "Please ensure AgentFlow is cloned in the current directory."
    exit 1
fi

# Run AgentFlow training with config
cd AgentFlow

python -m agentflow.verl.entrypoint \
    --config "${CONFIG_FILE}" \
    --task "${TASK}" \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name "${EXPERIMENT_NAME}"

cd ..

#==============================================================================
# Comparison (if running both modes)
#==============================================================================

if [ -n "${RUN_COMPARISON}" ]; then
    echo ""
    echo "=========================================="
    echo "Running Comparison: GRPO vs GiGPO"
    echo "=========================================="
    echo ""

    # Run GRPO
    echo "Training with GRPO..."
    bash "$0" "${TASK}" "grpo"

    # Run GiGPO
    echo "Training with GiGPO..."
    bash "$0" "${TASK}" "gigpo"

    # Compare results
    echo ""
    echo "Comparison complete!"
    echo "GRPO results: ./output/agentflow_grpo_${TASK}"
    echo "GiGPO results: ./output/agentflow_gigpo_${TASK}"
fi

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
echo "To run comparison with baseline:"
echo "  RUN_COMPARISON=1 ./examples/train_agentflow_gigpo.sh ${TASK}"
echo ""
