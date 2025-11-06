"""
GiGPO Configuration for AgentFlow

Provides configuration for upgrading AgentFlow from GRPO to GiGPO (Group-in-Group Policy Optimization).
GiGPO enables fine-grained credit assignment at step level, improving learning on multi-step agentic tasks.
"""

from typing import Dict, Any, Optional
import yaml
from pathlib import Path


class GiGPOConfig:
    """
    Configuration manager for GiGPO upgrade.

    Key differences from GRPO:
    - Step-level advantage estimation
    - Fine-grained credit assignment within groups
    - Better handling of long-horizon tasks
    """

    def __init__(self):
        self.default_config = self._create_default_config()

    def _create_default_config(self) -> Dict[str, Any]:
        """Create default GiGPO configuration."""
        return {
            # Algorithm selection
            'algorithm': {
                'adv_estimator': 'gigpo',  # Changed from 'grpo'

                # GiGPO-specific parameters
                'gigpo': {
                    'step_advantage_w': 1.0,  # Weight for step-level advantages
                    'mode': 'mean_std_norm',  # Normalization mode: 'mean_std_norm', 'mean_norm', or 'none'
                    'group_size': 8,  # Number of rollouts per group
                    'enable_step_level': True,  # Enable step-level credit assignment
                },

                # PPO hyperparameters (compatible with GiGPO)
                'ppo_mini_batch_size': 64,
                'ppo_micro_batch_size': 2,
                'kl_penalty': 'kl',  # KL penalty type
                'adv_estimator_coef': 1.0,
            },

            # Training configuration
            'trainer': {
                'total_epochs': 100,
                'default_local_dir': './output/agentflow_gigpo',
                'save_freq': 10,
                'test_freq': 5,
                'project_name': 'agentflow-gigpo',
                'experiment_name': 'gigpo-upgrade',
            },

            # Data configuration
            'data': {
                'train_batch_size': 256,
                'val_batch_size': 512,
                'max_prompt_length': 1024,
                'max_response_length': 2048,
            },

            # Model configuration
            'actor_rollout_ref': {
                'model': {
                    'path': 'Qwen/Qwen2.5-7B-Instruct',
                    'use_flash_attention': True,
                },
                'actor': {
                    'generation_config': {
                        'temperature': 0.7,
                        'top_p': 0.9,
                        'max_new_tokens': 2048,
                        'do_sample': True,
                    }
                }
            },

            # Critic model configuration (for PPO)
            'critic': {
                'model': {
                    'path': 'Qwen/Qwen2.5-7B-Instruct',
                    'use_flash_attention': True,
                },
                'ppo_micro_batch_size': 2,
            },

            # Environment configuration
            'env': {
                'env_name': 'agentflow',
                'max_steps': 10,
                'rollout': {
                    'n': 8,  # Number of rollouts per state (should match gigpo.group_size)
                    'temperature': 0.7,
                },
            },

            # Reward configuration
            'reward_model': {
                'enable_progress_rewards': False,  # Use sparse rewards by default
                'enable_efficiency_penalty': False,
            },
        }

    def get_config(self, custom_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Get GiGPO configuration with optional overrides.

        Args:
            custom_overrides: Dictionary of custom configuration overrides

        Returns:
            Complete configuration dictionary
        """
        config = self.default_config.copy()

        if custom_overrides:
            config = self._deep_update(config, custom_overrides)

        return config

    def _deep_update(self, base: Dict, override: Dict) -> Dict:
        """Recursively update nested dictionary."""
        result = base.copy()

        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_update(result[key], value)
            else:
                result[key] = value

        return result

    def save_config(self, output_path: str, custom_overrides: Optional[Dict[str, Any]] = None):
        """
        Save configuration to YAML file.

        Args:
            output_path: Path to save configuration file
            custom_overrides: Optional custom overrides
        """
        config = self.get_config(custom_overrides)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, indent=2)

        print(f"GiGPO configuration saved to {output_path}")

    def create_comparison_config(self, output_dir: str = "./configs"):
        """
        Create both GRPO and GiGPO configs for comparison.

        Args:
            output_dir: Directory to save configurations
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save GiGPO config
        gigpo_config = self.get_config()
        with open(output_path / "agentflow_gigpo.yaml", 'w') as f:
            yaml.dump(gigpo_config, f, default_flow_style=False, indent=2)

        # Create GRPO config for comparison
        grpo_config = self.get_config({
            'algorithm': {
                'adv_estimator': 'grpo',
                'grpo': {
                    'group_size': 8,
                }
            },
            'trainer': {
                'experiment_name': 'grpo-baseline',
            }
        })

        with open(output_path / "agentflow_grpo.yaml", 'w') as f:
            yaml.dump(grpo_config, f, default_flow_style=False, indent=2)

        print(f"Configuration files saved to {output_dir}/")
        print("  - agentflow_gigpo.yaml (GiGPO with step-level advantages)")
        print("  - agentflow_grpo.yaml (GRPO baseline)")


def create_gigpo_config(
    model_path: str = "Qwen/Qwen2.5-7B-Instruct",
    group_size: int = 8,
    max_steps: int = 10,
    total_epochs: int = 100,
    output_path: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function to create GiGPO configuration.

    Args:
        model_path: Path to model (HuggingFace model ID or local path)
        group_size: Number of rollouts per group for GiGPO
        max_steps: Maximum steps in agent execution
        total_epochs: Total training epochs
        output_path: Optional path to save configuration file
        **kwargs: Additional configuration overrides

    Returns:
        Configuration dictionary

    Example:
        >>> config = create_gigpo_config(
        ...     model_path="Qwen/Qwen2.5-7B-Instruct",
        ...     group_size=8,
        ...     total_epochs=50
        ... )
    """
    config_manager = GiGPOConfig()

    overrides = {
        'algorithm': {
            'gigpo': {
                'group_size': group_size,
            }
        },
        'actor_rollout_ref': {
            'model': {
                'path': model_path,
            }
        },
        'critic': {
            'model': {
                'path': model_path,
            }
        },
        'env': {
            'max_steps': max_steps,
            'rollout': {
                'n': group_size,
            }
        },
        'trainer': {
            'total_epochs': total_epochs,
        }
    }

    # Merge with any additional kwargs
    if kwargs:
        overrides = config_manager._deep_update(overrides, kwargs)

    config = config_manager.get_config(overrides)

    if output_path:
        config_manager.save_config(output_path, overrides)

    return config


def upgrade_agentflow_config(
    agentflow_config_path: str,
    output_path: str,
    gigpo_params: Optional[Dict[str, Any]] = None
):
    """
    Upgrade an existing AgentFlow configuration to use GiGPO.

    Args:
        agentflow_config_path: Path to existing AgentFlow config
        output_path: Path to save upgraded config
        gigpo_params: Optional GiGPO-specific parameters

    Example:
        >>> upgrade_agentflow_config(
        ...     "agentflow/verl/config.yaml",
        ...     "agentflow/verl/config_gigpo.yaml"
        ... )
    """
    # Load existing config
    with open(agentflow_config_path, 'r') as f:
        existing_config = yaml.safe_load(f)

    # Create upgrade changes
    upgrades = {
        'algorithm': {
            'adv_estimator': 'gigpo',
            'gigpo': gigpo_params or {
                'step_advantage_w': 1.0,
                'mode': 'mean_std_norm',
                'group_size': existing_config.get('env', {}).get('rollout', {}).get('n', 8),
                'enable_step_level': True,
            }
        }
    }

    config_manager = GiGPOConfig()
    upgraded_config = config_manager._deep_update(existing_config, upgrades)

    # Save upgraded config
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(upgraded_config, f, default_flow_style=False, indent=2)

    print(f"\n✓ AgentFlow configuration upgraded to GiGPO")
    print(f"  Input: {agentflow_config_path}")
    print(f"  Output: {output_path}")
    print(f"\nKey changes:")
    print(f"  - Algorithm: GRPO → GiGPO")
    print(f"  - Step-level advantages: Enabled")
    print(f"  - Group size: {upgrades['algorithm']['gigpo']['group_size']}")


def main():
    """Main entry point for configuration generation."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate GiGPO configuration for AgentFlow")

    parser.add_argument(
        '--mode',
        type=str,
        choices=['create', 'upgrade', 'compare'],
        default='create',
        help='Mode: create new config, upgrade existing, or create comparison configs'
    )
    parser.add_argument(
        '--input',
        type=str,
        help='Input config path (for upgrade mode)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./configs/agentflow_gigpo.yaml',
        help='Output config path'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='Qwen/Qwen2.5-7B-Instruct',
        help='Model path'
    )
    parser.add_argument(
        '--group-size',
        type=int,
        default=8,
        help='GiGPO group size'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Total training epochs'
    )

    args = parser.parse_args()

    if args.mode == 'create':
        # Create new GiGPO config
        config = create_gigpo_config(
            model_path=args.model,
            group_size=args.group_size,
            total_epochs=args.epochs,
            output_path=args.output
        )
        print(f"\n✓ GiGPO configuration created: {args.output}")

    elif args.mode == 'upgrade':
        # Upgrade existing config
        if not args.input:
            print("Error: --input required for upgrade mode")
            return

        upgrade_agentflow_config(
            agentflow_config_path=args.input,
            output_path=args.output
        )

    elif args.mode == 'compare':
        # Create comparison configs
        config_manager = GiGPOConfig()
        output_dir = Path(args.output).parent if args.output != './configs/agentflow_gigpo.yaml' else './configs'
        config_manager.create_comparison_config(output_dir=str(output_dir))


if __name__ == "__main__":
    main()
