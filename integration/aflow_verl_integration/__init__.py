"""
AFlow-verl Integration Module

This module provides integration between AFlow's workflow optimization system
and verl-agent's reinforcement learning framework.

Key components:
- workflow_env: Converts AFlow workflows into verl-compatible environments
- workflow_prompts: Generates prompts for workflow execution
- workflow_reward: Computes rewards based on workflow outcomes
- prepare_workflow_data: Prepares AFlow data for verl training
- rl_guided_optimizer: Implements feedback loop between RL and workflow optimization
"""

__version__ = "0.1.0"

from .workflow_env import AFlowWorkflowEnv
from .workflow_prompts import AFlowWorkflowPrompt
from .workflow_reward import AFlowRewardManager

__all__ = [
    'AFlowWorkflowEnv',
    'AFlowWorkflowPrompt',
    'AFlowRewardManager',
]
