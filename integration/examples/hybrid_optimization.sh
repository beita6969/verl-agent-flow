#!/bin/bash

# Hybrid Optimization: Iterative loop between AFlow workflow optimization and verl-agent RL training
# This implements the RL-guided workflow refinement approach

set -e

#==============================================================================
# Configuration
#==============================================================================

DATASET="${1:-GSM8K}"
NUM_ITERATIONS="${2:-5}"
AFLOW_ROUNDS="${3:-3}"
RL_EPOCHS="${4:-20}"

OUTPUT_DIR="./output/hybrid_optimization_${DATASET}"

#==============================================================================
# Main Loop
#==============================================================================

echo "=========================================="
echo "Hybrid AFlow-verl Optimization"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Dataset: ${DATASET}"
echo "  Iterations: ${NUM_ITERATIONS}"
echo "  AFlow Rounds: ${AFLOW_ROUNDS}"
echo "  RL Epochs: ${RL_EPOCHS}"
echo "  Output: ${OUTPUT_DIR}"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd):$(pwd)/verl-agent:$(pwd)/AFlow:$(pwd)/integration"

# Run hybrid optimization
python -m integration.aflow_verl_integration.rl_guided_optimizer \
    --dataset "${DATASET}" \
    --iterations "${NUM_ITERATIONS}" \
    --aflow-rounds "${AFLOW_ROUNDS}" \
    --rl-epochs "${RL_EPOCHS}" \
    --output-dir "${OUTPUT_DIR}"

echo ""
echo "=========================================="
echo "Hybrid Optimization Complete!"
echo "=========================================="
echo ""
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Iteration history:"
for i in $(seq 0 $((NUM_ITERATIONS - 1))); do
    if [ -f "${OUTPUT_DIR}/iteration_${i}/results.json" ]; then
        echo "  Iteration ${i}: See ${OUTPUT_DIR}/iteration_${i}/results.json"
    fi
done
echo ""
