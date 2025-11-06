"""
AFlow Workflow Environment for verl-agent

Converts AFlow-generated workflows into gym-compatible environments
that can be used for reinforcement learning training with verl-agent.
"""

import sys
import os
import importlib.util
from typing import Dict, Any, List, Tuple, Optional
import re
import asyncio

# Add paths for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AFlow'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../verl-agent'))


class WorkflowNode:
    """Represents a node in the workflow graph."""

    def __init__(self, name: str, operator: str, description: str = ""):
        self.name = name
        self.operator = operator
        self.description = description
        self.inputs = {}
        self.outputs = []

    def __repr__(self):
        return f"WorkflowNode(name={self.name}, operator={self.operator})"


class AFlowWorkflowEnv:
    """
    Environment that executes an AFlow-generated workflow structure.
    The agent learns to make optimal decisions at each workflow node.

    This environment treats an AFlow workflow as a state machine where:
    - States: Workflow nodes with current context
    - Actions: Operator invocations with parameters
    - Rewards: Task success (sparse) + optional shaped rewards
    - Observations: Problem description + current workflow state + available actions
    """

    def __init__(
        self,
        workflow_path: str,
        dataset_name: str,
        benchmark_class=None,
        llm_config: Optional[Dict] = None,
        max_steps: int = 10,
        enable_progress_rewards: bool = False,
        enable_efficiency_penalty: bool = False,
    ):
        """
        Initialize the workflow environment.

        Args:
            workflow_path: Path to the AFlow workflow Python file
            dataset_name: Name of the dataset (GSM8K, MATH, etc.)
            benchmark_class: Benchmark class for evaluation
            llm_config: Configuration for LLM used in operators
            max_steps: Maximum steps allowed in workflow execution
            enable_progress_rewards: Whether to give intermediate rewards for progress
            enable_efficiency_penalty: Whether to penalize inefficient execution
        """
        self.workflow_path = workflow_path
        self.dataset_name = dataset_name
        self.benchmark_class = benchmark_class
        self.llm_config = llm_config or {}
        self.max_steps = max_steps
        self.enable_progress_rewards = enable_progress_rewards
        self.enable_efficiency_penalty = enable_efficiency_penalty

        # Load workflow
        self.workflow = self._load_workflow()

        # Execution state
        self.current_problem = None
        self.current_step = 0
        self.execution_trace = []
        self.intermediate_results = {}
        self.done = False

        # Operator registry
        self.operators = self._register_operators()

    def _load_workflow(self):
        """Load the workflow class from the provided path."""
        try:
            spec = importlib.util.spec_from_file_location("workflow_module", self.workflow_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Find the Workflow class in the module
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, type) and attr_name.endswith('Workflow'):
                    return attr

            raise ValueError(f"No Workflow class found in {self.workflow_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load workflow from {self.workflow_path}: {e}")

    def _register_operators(self) -> Dict[str, callable]:
        """Register available operators that can be used in workflows."""
        # Import AFlow operators
        try:
            from scripts.operator import (
                Generate, Format, Review, Revise,
                Ensemble, Test, Programmer
            )

            return {
                'Generate': Generate,
                'Format': Format,
                'Review': Review,
                'Revise': Revise,
                'Ensemble': Ensemble,
                'Test': Test,
                'Programmer': Programmer,
            }
        except ImportError:
            # Fallback to dummy operators for testing
            return self._create_dummy_operators()

    def _create_dummy_operators(self) -> Dict[str, callable]:
        """Create dummy operators for testing without full AFlow installation."""
        class DummyOperator:
            def __init__(self, name):
                self.name = name

            async def __call__(self, *args, **kwargs):
                return f"[{self.name} output]"

        operators = ['Generate', 'Format', 'Review', 'Revise', 'Ensemble', 'Test', 'Programmer']
        return {op: DummyOperator(op) for op in operators}

    def reset(self, problem: str, ground_truth: str = "") -> Dict[str, Any]:
        """
        Reset the environment with a new problem.

        Args:
            problem: The problem statement to solve
            ground_truth: The ground truth answer (for reward computation)

        Returns:
            observation: Dictionary containing the initial observation
        """
        self.current_problem = problem
        self.ground_truth = ground_truth
        self.current_step = 0
        self.execution_trace = []
        self.intermediate_results = {}
        self.done = False

        # Create initial observation
        observation = self._build_observation()

        return observation

    def _build_observation(self) -> Dict[str, Any]:
        """
        Build the current observation for the agent.

        Returns a dictionary with:
        - text: Natural language description of current state
        - problem: The original problem
        - step: Current step number
        - trace: Execution history
        - available_operators: List of operators that can be used
        """
        trace_summary = self._format_trace_summary()

        observation = {
            'text': f"""Problem: {self.current_problem}

Current Step: {self.current_step}/{self.max_steps}

Execution History:
{trace_summary}

You are executing a problem-solving workflow. Choose the next operator to apply and specify its parameters.

Available Operators: {', '.join(self.operators.keys())}

Respond with your action in this format:
<operator>OperatorName</operator>
<input>Your input to the operator</input>
""",
            'problem': self.current_problem,
            'step': self.current_step,
            'trace': self.execution_trace.copy(),
            'available_operators': list(self.operators.keys()),
        }

        return observation

    def _format_trace_summary(self) -> str:
        """Format the execution trace for display."""
        if not self.execution_trace:
            return "(No steps executed yet)"

        summary = []
        for i, step in enumerate(self.execution_trace[-3:], start=max(0, len(self.execution_trace) - 3)):
            summary.append(f"  Step {i}: {step['operator']} -> {step['result'][:100]}...")

        return "\n".join(summary)

    def step(self, action_text: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action_text: The agent's action (operator choice + parameters)

        Returns:
            observation: New observation after taking action
            reward: Reward for this step
            done: Whether the episode is complete
            info: Additional information
        """
        if self.done:
            raise RuntimeError("Episode is already done. Call reset() to start a new episode.")

        # Parse action
        operator, input_text = self._parse_action(action_text)

        # Execute operator
        result, success = self._execute_operator(operator, input_text)

        # Record in trace
        self.execution_trace.append({
            'step': self.current_step,
            'operator': operator,
            'input': input_text,
            'result': result,
            'success': success,
        })

        self.current_step += 1

        # Check if done
        self.done = self._check_done(result)

        # Compute reward
        reward = self._compute_reward(result, success)

        # Build new observation
        observation = self._build_observation() if not self.done else {}

        # Additional info
        info = {
            'operator': operator,
            'success': success,
            'trace_length': len(self.execution_trace),
        }

        return observation, reward, self.done, info

    def _parse_action(self, action_text: str) -> Tuple[str, str]:
        """
        Parse the agent's action text to extract operator and input.

        Expected format:
        <operator>OperatorName</operator>
        <input>Input text</input>
        """
        # Extract operator
        operator_match = re.search(r'<operator>(.*?)</operator>', action_text, re.IGNORECASE | re.DOTALL)
        input_match = re.search(r'<input>(.*?)</input>', action_text, re.IGNORECASE | re.DOTALL)

        if operator_match:
            operator = operator_match.group(1).strip()
        else:
            # Fallback: try to find operator name in text
            for op_name in self.operators.keys():
                if op_name.lower() in action_text.lower():
                    operator = op_name
                    break
            else:
                operator = 'Generate'  # Default fallback

        if input_match:
            input_text = input_match.group(1).strip()
        else:
            # Use entire action text as input
            input_text = action_text

        return operator, input_text

    def _execute_operator(self, operator: str, input_text: str) -> Tuple[str, bool]:
        """
        Execute the specified operator with the given input.

        Returns:
            result: The operator's output
            success: Whether the execution was successful
        """
        if operator not in self.operators:
            return f"Error: Unknown operator '{operator}'", False

        try:
            # Get operator instance
            op_instance = self.operators[operator]

            # Execute operator (handle both sync and async)
            if asyncio.iscoroutinefunction(op_instance):
                loop = asyncio.get_event_loop()
                result = loop.run_until_complete(op_instance(input_text))
            else:
                result = op_instance(input_text)

            return str(result), True
        except Exception as e:
            return f"Error executing {operator}: {str(e)}", False

    def _check_done(self, result: str) -> bool:
        """
        Check if the episode should terminate.

        Terminal conditions:
        1. Max steps reached
        2. Result contains final answer indicator
        3. Explicit STOP signal
        """
        if self.current_step >= self.max_steps:
            return True

        # Check for final answer indicators
        final_indicators = [
            'final answer',
            'therefore',
            'the answer is',
            '\\boxed{',
            '<answer>',
        ]

        result_lower = result.lower()
        for indicator in final_indicators:
            if indicator in result_lower:
                return True

        return False

    def _compute_reward(self, result: str, success: bool) -> float:
        """
        Compute the reward for the current step.

        Reward structure:
        - Sparse: Only at episode end based on task success
        - Dense (optional): Progress rewards during execution
        """
        reward = 0.0

        # If episode is done, compute task reward
        if self.done:
            reward += self._compute_task_reward(result)

        # Optional: Progress rewards
        if self.enable_progress_rewards and success:
            reward += 0.1  # Small reward for successful operator execution

        # Optional: Efficiency penalty
        if self.enable_efficiency_penalty:
            # Penalize if taking too many steps
            optimal_length = 5  # Could be learned
            if self.current_step > optimal_length:
                reward -= 0.05

        return reward

    def _compute_task_reward(self, final_result: str) -> float:
        """
        Compute reward based on task success.

        This should compare the final result with ground truth.
        """
        if not hasattr(self, 'ground_truth') or not self.ground_truth:
            # No ground truth available, use heuristic
            return 1.0 if self._has_valid_answer(final_result) else 0.0

        # Use benchmark-specific evaluation if available
        if self.benchmark_class:
            try:
                score = self.benchmark_class.calculate_score(self.ground_truth, final_result)
                return float(score)
            except:
                pass

        # Simple string matching fallback
        return 1.0 if self._answers_match(self.ground_truth, final_result) else 0.0

    def _has_valid_answer(self, text: str) -> bool:
        """Check if text contains a valid answer."""
        # Look for answer patterns
        patterns = [
            r'\\boxed{.*?}',
            r'<answer>.*?</answer>',
            r'the answer is:?\s*\S+',
            r'therefore,?\s*\S+',
        ]

        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True

        return False

    def _answers_match(self, ground_truth: str, predicted: str) -> bool:
        """Check if predicted answer matches ground truth."""
        # Normalize both strings
        gt_norm = re.sub(r'[^a-z0-9]', '', ground_truth.lower())
        pred_norm = re.sub(r'[^a-z0-9]', '', predicted.lower())

        return gt_norm in pred_norm or pred_norm in gt_norm

    def get_final_result(self) -> str:
        """Get the final result from the execution trace."""
        if not self.execution_trace:
            return ""
        return self.execution_trace[-1]['result']

    def get_trace_summary(self) -> Dict[str, Any]:
        """Get a summary of the execution trace for analysis."""
        return {
            'num_steps': len(self.execution_trace),
            'operators_used': [step['operator'] for step in self.execution_trace],
            'success_rate': sum(1 for step in self.execution_trace if step['success']) / max(1, len(self.execution_trace)),
            'final_result': self.get_final_result(),
        }


# For compatibility with verl-agent's environment manager interface
class AFlowWorkflowEnvManager:
    """
    Manager class compatible with verl-agent's EnvironmentManagerBase.
    """

    def __init__(self, workflow_path: str, dataset_name: str, **kwargs):
        self.workflow_path = workflow_path
        self.dataset_name = dataset_name
        self.kwargs = kwargs
        self.env = None

    def reset(self, **kwargs):
        """Reset environment with new problem."""
        problem = kwargs.get('problem', '')
        ground_truth = kwargs.get('ground_truth', '')

        self.env = AFlowWorkflowEnv(
            self.workflow_path,
            self.dataset_name,
            **self.kwargs
        )

        return self.env.reset(problem, ground_truth)

    def step(self, action):
        """Take a step in the environment."""
        if self.env is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        return self.env.step(action)

    def close(self):
        """Close the environment."""
        self.env = None
