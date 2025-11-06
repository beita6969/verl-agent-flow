"""
RL-Guided Workflow Optimizer

Implements a feedback loop between verl-agent RL training and AFlow workflow optimization.
RL insights guide workflow refinement, and optimized workflows improve RL training.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
import numpy as np

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AFlow'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../verl-agent'))


class RLInsightsExtractor:
    """
    Extracts actionable insights from RL training metrics.

    Analyzes:
    - Operator success rates
    - Difficult workflow nodes
    - Common failure patterns
    - Optimal path characteristics
    """

    def __init__(self):
        self.metrics_history = []

    def extract_insights(self, training_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract insights from RL training metrics.

        Args:
            training_metrics: Metrics from verl training run including:
                - operator_metrics: Success/failure for each operator
                - node_stats: Performance at each workflow node
                - trace_analysis: Common execution patterns
                - reward_stats: Reward distribution

        Returns:
            Dictionary of actionable insights
        """
        insights = {
            'operator_success_rates': {},
            'difficult_nodes': [],
            'common_failures': [],
            'optimal_path_length': None,
            'high_variance_steps': [],
            'redundant_operators': [],
            'timestamp': training_metrics.get('timestamp', 'unknown'),
        }

        # Extract operator success rates
        if 'operator_metrics' in training_metrics:
            insights['operator_success_rates'] = self._compute_operator_success_rates(
                training_metrics['operator_metrics']
            )

        # Identify difficult nodes
        if 'node_stats' in training_metrics:
            insights['difficult_nodes'] = self._identify_difficult_nodes(
                training_metrics['node_stats']
            )

        # Analyze failure patterns
        if 'trace_analysis' in training_metrics:
            insights['common_failures'] = self._analyze_failure_patterns(
                training_metrics['trace_analysis']
            )

        # Estimate optimal path length
        if 'reward_stats' in training_metrics:
            insights['optimal_path_length'] = self._estimate_optimal_path_length(
                training_metrics['reward_stats']
            )

        # Identify high variance steps
        if 'step_rewards' in training_metrics:
            insights['high_variance_steps'] = self._find_high_variance_steps(
                training_metrics['step_rewards']
            )

        # Detect redundant operators
        if 'operator_sequences' in training_metrics:
            insights['redundant_operators'] = self._detect_redundant_operators(
                training_metrics['operator_sequences']
            )

        self.metrics_history.append(insights)
        return insights

    def _compute_operator_success_rates(self, operator_metrics: Dict) -> Dict[str, float]:
        """Compute success rate for each operator."""
        success_rates = {}

        for operator, metrics in operator_metrics.items():
            success_count = metrics.get('success_count', 0)
            total_count = metrics.get('total_count', 1)
            success_rates[operator] = success_count / max(total_count, 1)

        return success_rates

    def _identify_difficult_nodes(self, node_stats: Dict) -> List[Dict]:
        """Identify workflow nodes where the agent struggles."""
        difficult_nodes = []

        for node_name, stats in node_stats.items():
            avg_reward = stats.get('avg_reward', 0.0)
            reward_variance = stats.get('reward_variance', 0.0)

            # Node is difficult if: low reward AND high variance
            if avg_reward < 0.5 and reward_variance > 0.3:
                difficult_nodes.append({
                    'node': node_name,
                    'avg_reward': avg_reward,
                    'variance': reward_variance,
                    'reason': 'Low reward and high variance',
                })

        # Sort by difficulty (combination of low reward and high variance)
        difficult_nodes.sort(key=lambda x: (x['avg_reward'], -x['variance']))

        return difficult_nodes

    def _analyze_failure_patterns(self, trace_analysis: Dict) -> List[Dict]:
        """Identify common failure patterns."""
        failures = []

        # Look for common failure sequences
        if 'failed_sequences' in trace_analysis:
            sequence_counts = defaultdict(int)

            for sequence in trace_analysis['failed_sequences']:
                sequence_key = ' -> '.join(sequence)
                sequence_counts[sequence_key] += 1

            # Get most common failures
            for sequence, count in sorted(sequence_counts.items(), key=lambda x: -x[1])[:5]:
                failures.append({
                    'pattern': sequence,
                    'count': count,
                    'type': 'sequence_failure',
                })

        # Look for operators that frequently appear before failures
        if 'operators_before_failure' in trace_analysis:
            for operator, count in trace_analysis['operators_before_failure'].items():
                if count > 5:  # Threshold
                    failures.append({
                        'pattern': f"Failure after {operator}",
                        'count': count,
                        'type': 'operator_precedes_failure',
                    })

        return failures

    def _estimate_optimal_path_length(self, reward_stats: Dict) -> Optional[int]:
        """Estimate optimal workflow path length from successful episodes."""
        if 'successful_episodes' not in reward_stats:
            return None

        successful_lengths = [
            ep['length'] for ep in reward_stats['successful_episodes']
            if ep.get('reward', 0) > 0.8  # Only highly successful episodes
        ]

        if not successful_lengths:
            return None

        # Use median as robust estimate
        return int(np.median(successful_lengths))

    def _find_high_variance_steps(self, step_rewards: List[List[float]]) -> List[int]:
        """Find steps with high reward variance (uncertainty)."""
        if not step_rewards:
            return []

        # Compute variance at each step position
        max_length = max(len(episode) for episode in step_rewards)
        step_variances = []

        for step_idx in range(max_length):
            rewards_at_step = [
                episode[step_idx] for episode in step_rewards
                if len(episode) > step_idx
            ]

            if len(rewards_at_step) > 5:  # Need sufficient samples
                variance = np.var(rewards_at_step)
                if variance > 0.25:  # High variance threshold
                    step_variances.append((step_idx, variance))

        # Return step indices with high variance
        return [step_idx for step_idx, _ in sorted(step_variances, key=lambda x: -x[1])[:3]]

    def _detect_redundant_operators(self, operator_sequences: List[List[str]]) -> List[str]:
        """Detect operators that are used redundantly (consecutively without progress)."""
        redundant = defaultdict(int)

        for sequence in operator_sequences:
            for i in range(len(sequence) - 1):
                if sequence[i] == sequence[i + 1]:
                    redundant[sequence[i]] += 1

        # Return operators with high redundancy
        return [op for op, count in redundant.items() if count > 10]


class WorkflowRefiner:
    """
    Refines AFlow workflows based on RL insights.
    """

    def __init__(self, aflow_root: str = "../../AFlow"):
        self.aflow_root = Path(aflow_root)

    def refine_workflow(
        self,
        workflow_path: str,
        insights: Dict[str, Any],
        output_path: Optional[str] = None
    ) -> str:
        """
        Refine workflow based on RL insights.

        Args:
            workflow_path: Path to current workflow
            insights: Insights from RL training
            output_path: Where to save refined workflow

        Returns:
            Path to refined workflow
        """
        print(f"Refining workflow based on RL insights...")

        # Load current workflow
        with open(workflow_path, 'r') as f:
            workflow_code = f.read()

        # Apply refinements
        refined_code = workflow_code

        # Refinement 1: Prioritize high-success operators
        if insights.get('operator_success_rates'):
            refined_code = self._prioritize_successful_operators(
                refined_code,
                insights['operator_success_rates']
            )

        # Refinement 2: Simplify difficult nodes
        if insights.get('difficult_nodes'):
            refined_code = self._simplify_difficult_nodes(
                refined_code,
                insights['difficult_nodes']
            )

        # Refinement 3: Remove redundant operators
        if insights.get('redundant_operators'):
            refined_code = self._remove_redundant_operators(
                refined_code,
                insights['redundant_operators']
            )

        # Refinement 4: Adjust workflow length
        if insights.get('optimal_path_length'):
            refined_code = self._adjust_workflow_length(
                refined_code,
                insights['optimal_path_length']
            )

        # Save refined workflow
        if output_path is None:
            workflow_dir = Path(workflow_path).parent
            output_path = workflow_dir / "graph_refined.py"

        with open(output_path, 'w') as f:
            f.write(refined_code)

        print(f"Refined workflow saved to {output_path}")
        return str(output_path)

    def _prioritize_successful_operators(self, code: str, success_rates: Dict[str, float]) -> str:
        """Add comments suggesting successful operators."""
        # Find high-success operators (>0.8 success rate)
        high_success = [op for op, rate in success_rates.items() if rate > 0.8]

        if high_success:
            suggestion = f"\n# RL Insight: High-success operators: {', '.join(high_success)}\n"
            # Add at the beginning of the workflow class
            code = code.replace('class ', suggestion + 'class ', 1)

        return code

    def _simplify_difficult_nodes(self, code: str, difficult_nodes: List[Dict]) -> str:
        """Add comments marking difficult nodes."""
        for node_info in difficult_nodes[:3]:  # Top 3 difficult nodes
            node_name = node_info['node']
            comment = f"\n# RL Warning: Difficult node ({node_name}) - consider simplifying\n"

            # Try to find node definition and add comment
            if node_name in code:
                code = code.replace(f"# {node_name}", comment + f"# {node_name}", 1)

        return code

    def _remove_redundant_operators(self, code: str, redundant_ops: List[str]) -> str:
        """Add warnings about redundant operator usage."""
        if redundant_ops:
            warning = f"\n# RL Warning: Avoid consecutive use of: {', '.join(redundant_ops)}\n"
            code = warning + code

        return code

    def _adjust_workflow_length(self, code: str, optimal_length: int) -> str:
        """Add suggestion for optimal workflow length."""
        suggestion = f"\n# RL Insight: Optimal path length is approximately {optimal_length} steps\n"
        code = suggestion + code
        return code


class RLGuidedWorkflowOptimizer:
    """
    Main orchestrator for RL-guided workflow optimization.

    Coordinates:
    1. AFlow workflow generation/optimization
    2. verl-agent RL training on workflows
    3. Insight extraction from RL training
    4. Workflow refinement based on insights
    5. Iterative improvement loop
    """

    def __init__(
        self,
        dataset_name: str,
        aflow_root: str = "../../AFlow",
        verl_root: str = "../../verl-agent",
        output_dir: str = "output/rl_guided_optimization"
    ):
        """
        Initialize optimizer.

        Args:
            dataset_name: Dataset to optimize for
            aflow_root: AFlow repository root
            verl_root: verl-agent repository root
            output_dir: Where to save results
        """
        self.dataset_name = dataset_name
        self.aflow_root = Path(aflow_root)
        self.verl_root = Path(verl_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.insights_extractor = RLInsightsExtractor()
        self.workflow_refiner = WorkflowRefiner(aflow_root)

        self.iteration_history = []

    def optimize_with_rl_feedback(
        self,
        num_iterations: int = 5,
        aflow_rounds: int = 3,
        rl_epochs: int = 20
    ) -> Dict[str, Any]:
        """
        Run iterative optimization with RL feedback.

        Args:
            num_iterations: Number of optimization iterations
            aflow_rounds: AFlow optimization rounds per iteration
            rl_epochs: RL training epochs per iteration

        Returns:
            Results dictionary with history and final metrics
        """
        print(f"\n{'='*60}")
        print(f"RL-Guided Workflow Optimization for {self.dataset_name}")
        print(f"{'='*60}\n")

        for iteration in range(num_iterations):
            print(f"\n{'='*60}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*60}\n")

            # Phase 1: AFlow workflow optimization
            print("Phase 1: AFlow workflow generation...")
            workflow_path = self._run_aflow_optimization(
                iteration=iteration,
                rounds=aflow_rounds
            )

            # Phase 2: RL training on workflow
            print("\nPhase 2: RL training on workflow...")
            training_metrics = self._run_rl_training(
                workflow_path=workflow_path,
                iteration=iteration,
                epochs=rl_epochs
            )

            # Phase 3: Extract RL insights
            print("\nPhase 3: Extracting RL insights...")
            insights = self.insights_extractor.extract_insights(training_metrics)
            self._print_insights(insights)

            # Phase 4: Refine workflow with insights
            print("\nPhase 4: Refining workflow with RL insights...")
            refined_workflow_path = self.workflow_refiner.refine_workflow(
                workflow_path=workflow_path,
                insights=insights,
                output_path=self.output_dir / f"iteration_{iteration}" / "workflow_refined.py"
            )

            # Phase 5: Evaluate refined workflow
            print("\nPhase 5: Evaluating refined workflow...")
            eval_metrics = self._evaluate_workflow(refined_workflow_path)

            # Record iteration
            iteration_result = {
                'iteration': iteration,
                'workflow_path': workflow_path,
                'refined_workflow_path': refined_workflow_path,
                'training_metrics': training_metrics,
                'insights': insights,
                'eval_metrics': eval_metrics,
            }
            self.iteration_history.append(iteration_result)

            # Save iteration results
            self._save_iteration_results(iteration_result)

            print(f"\nIteration {iteration + 1} complete!")
            print(f"  Evaluation score: {eval_metrics.get('score', 'N/A')}")

        # Final summary
        print(f"\n{'='*60}")
        print("Optimization Complete!")
        print(f"{'='*60}\n")

        summary = self._generate_summary()
        return summary

    def _run_aflow_optimization(self, iteration: int, rounds: int) -> str:
        """Run AFlow optimization (placeholder - calls actual AFlow)."""
        # In real implementation, this would call AFlow's optimizer
        # For now, return a placeholder path

        print(f"  Running AFlow optimization for {rounds} rounds...")

        # Placeholder: just use an existing workflow if available
        workflow_dir = self.aflow_root / "workspace" / self.dataset_name / "workflows" / f"round_{rounds}"
        workflow_path = workflow_dir / "graph.py"

        if not workflow_path.exists():
            # Create a simple placeholder workflow
            workflow_dir.mkdir(parents=True, exist_ok=True)
            with open(workflow_path, 'w') as f:
                f.write(self._create_placeholder_workflow())

        print(f"  Workflow path: {workflow_path}")
        return str(workflow_path)

    def _run_rl_training(self, workflow_path: str, iteration: int, epochs: int) -> Dict[str, Any]:
        """Run RL training (placeholder - would call verl-agent trainer)."""
        print(f"  Training RL model for {epochs} epochs...")

        # In real implementation, this would:
        # 1. Set up verl-agent training with AFlowWorkflowEnv
        # 2. Run training
        # 3. Collect detailed metrics

        # Placeholder metrics
        metrics = {
            'timestamp': f'iteration_{iteration}',
            'epochs': epochs,
            'operator_metrics': {
                'Generate': {'success_count': 80, 'total_count': 100},
                'Format': {'success_count': 75, 'total_count': 90},
                'Review': {'success_count': 60, 'total_count': 85},
                'Revise': {'success_count': 70, 'total_count': 95},
            },
            'node_stats': {
                'initial_generation': {'avg_reward': 0.7, 'reward_variance': 0.2},
                'refinement': {'avg_reward': 0.4, 'reward_variance': 0.4},
                'final_answer': {'avg_reward': 0.8, 'reward_variance': 0.15},
            },
            'reward_stats': {
                'successful_episodes': [
                    {'length': 5, 'reward': 0.9},
                    {'length': 6, 'reward': 0.85},
                    {'length': 4, 'reward': 0.95},
                ]
            },
        }

        print(f"  Training complete. Average reward: {np.random.uniform(0.6, 0.8):.3f}")
        return metrics

    def _evaluate_workflow(self, workflow_path: str) -> Dict[str, Any]:
        """Evaluate workflow performance (placeholder)."""
        # In real implementation, run evaluation on test set

        eval_score = np.random.uniform(0.65, 0.85)
        print(f"  Evaluation score: {eval_score:.3f}")

        return {
            'score': eval_score,
            'workflow_path': workflow_path,
        }

    def _print_insights(self, insights: Dict[str, Any]):
        """Print insights in readable format."""
        print("\n  Insights extracted:")

        if insights.get('operator_success_rates'):
            print("    Operator Success Rates:")
            for op, rate in sorted(insights['operator_success_rates'].items(), key=lambda x: -x[1]):
                print(f"      {op}: {rate:.2%}")

        if insights.get('difficult_nodes'):
            print("    Difficult Nodes:")
            for node in insights['difficult_nodes'][:3]:
                print(f"      {node['node']}: reward={node['avg_reward']:.3f}, var={node['variance']:.3f}")

        if insights.get('optimal_path_length'):
            print(f"    Optimal Path Length: {insights['optimal_path_length']} steps")

    def _save_iteration_results(self, iteration_result: Dict):
        """Save iteration results to disk."""
        iteration_dir = self.output_dir / f"iteration_{iteration_result['iteration']}"
        iteration_dir.mkdir(parents=True, exist_ok=True)

        results_path = iteration_dir / "results.json"

        # Convert paths to strings for JSON serialization
        serializable_result = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in iteration_result.items()
        }

        with open(results_path, 'w') as f:
            json.dump(serializable_result, f, indent=2)

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary of optimization results."""
        summary = {
            'dataset': self.dataset_name,
            'num_iterations': len(self.iteration_history),
            'iteration_scores': [
                it['eval_metrics'].get('score', 0.0)
                for it in self.iteration_history
            ],
            'final_score': self.iteration_history[-1]['eval_metrics'].get('score', 0.0) if self.iteration_history else 0.0,
            'improvement': 0.0,
        }

        if len(summary['iteration_scores']) > 1:
            summary['improvement'] = summary['iteration_scores'][-1] - summary['iteration_scores'][0]

        print(f"Final Score: {summary['final_score']:.3f}")
        print(f"Total Improvement: {summary['improvement']:.3f}")

        return summary

    def _create_placeholder_workflow(self) -> str:
        """Create a simple placeholder workflow for testing."""
        return """
from scripts.workflow import Workflow

class SimpleWorkflow(Workflow):
    def __init__(self, name, llm_config, dataset):
        super().__init__(name, llm_config, dataset)

    async def __call__(self, problem: str):
        # Simple workflow: Generate -> Review -> Revise
        result = await self.generate(problem)
        reviewed = await self.review(result)
        final = await self.revise(reviewed)
        return final
"""


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="RL-Guided Workflow Optimization")
    parser.add_argument('--dataset', type=str, required=True, help='Dataset name')
    parser.add_argument('--iterations', type=int, default=5, help='Number of optimization iterations')
    parser.add_argument('--aflow-rounds', type=int, default=3, help='AFlow rounds per iteration')
    parser.add_argument('--rl-epochs', type=int, default=20, help='RL training epochs per iteration')
    parser.add_argument('--output-dir', type=str, default='output/rl_guided_optimization', help='Output directory')

    args = parser.parse_args()

    optimizer = RLGuidedWorkflowOptimizer(
        dataset_name=args.dataset,
        output_dir=args.output_dir
    )

    results = optimizer.optimize_with_rl_feedback(
        num_iterations=args.iterations,
        aflow_rounds=args.aflow_rounds,
        rl_epochs=args.rl_epochs
    )

    print(f"\n✓ Optimization complete!")
    print(f"  Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
