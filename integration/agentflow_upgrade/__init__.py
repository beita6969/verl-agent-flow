"""
AgentFlow Upgrade Module

Upgrades AgentFlow with verl-agent's advanced features:
- GiGPO algorithm for fine-grained credit assignment
- Enhanced memory management
- Episode-based reward handling
"""

__version__ = "0.1.0"

from .gigpo_config import create_gigpo_config
from .enhanced_memory import AgentFlowEnhancedMemory

__all__ = [
    'create_gigpo_config',
    'AgentFlowEnhancedMemory',
]
