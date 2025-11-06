"""
Reward Manager for AFlow Workflow Environments

Computes rewards based on workflow execution outcomes, supporting both
sparse (episode-level) and dense (step-level) reward structures.
"""

import re
import torch
from typing import Dict, List, Any, Optional, Callable
import sys
import os

# Add verl-agent path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../verl-agent'))


class AFlowRewardManager:
    """
    Computes rewards for workflow execution in verl-agent training.

    Supports multiple reward strategies:
    1. Sparse rewards: Only final task success/failure
    2. Dense rewards: Intermediate progress signals
    3. Shaped rewards: Efficiency bonuses/penalties
    4. Hybrid: Combination of above
    """

    def __init__(
        self,
        tokenizer,
        reward_mode: str = "sparse",
        enable_progress_rewards: bool = False,
        enable_efficiency_penalty: bool = False,
        optimal_path_length: int = 5,
        benchmark_evaluator: Optional[Callable] = None,
    ):
        """
        Initialize reward manager.

        Args:
            tokenizer: Tokenizer for identifying response boundaries
            reward_mode: "sparse", "dense", or "hybrid"
            enable_progress_rewards: Give small rewards for successful steps
            enable_efficiency_penalty: Penalize inefficient execution paths
            optimal_path_length: Expected number of steps for efficient solution
            benchmark_evaluator: Function to evaluate final answers (ground_truth, predicted) -> score
        """
        self.tokenizer = tokenizer
        self.reward_mode = reward_mode
        self.enable_progress_rewards = enable_progress_rewards
        self.enable_efficiency_penalty = enable_efficiency_penalty
        self.optimal_path_length = optimal_path_length
        self.benchmark_evaluator = benchmark_evaluator

    def __call__(self, data, return_dict: bool = False):
        """
        Compute rewards for a batch of rollout data.

        Args:
            data: DataProto object containing rollout data with:
                - batch['responses']: Tensor of token IDs
                - batch['attention_mask']: Attention mask
                - non_tensor_batch: Contains execution traces, ground truth, etc.
            return_dict: Whether to return detailed reward breakdown

        Returns:
            reward_tensor: Rewards aligned with response tokens
            (optional) reward_dict: Detailed reward breakdown
        """
        # Get batch information
        batch = data.batch
        non_tensor = data.non_tensor_batch

        # Initialize reward tensor (same shape as responses)
        reward_tensor = torch.zeros_like(batch['responses'], dtype=torch.float32)

        # Detailed breakdown for analysis
        reward_dict = {
            'task_rewards': [],
            'progress_rewards': [],
            'efficiency_penalties': [],
            'total_rewards': [],
        }

        # Process each sample in batch
        for i in range(len(data)):
            # Extract execution trace and outcome
            trace = non_tensor.get('execution_trace', [])[i] if isinstance(non_tensor.get('execution_trace', []), list) else []
            final_result = non_tensor.get('final_result', [''])[i] if isinstance(non_tensor.get('final_result', ['']), list) else ''
            ground_truth = non_tensor.get('ground_truth', [''])[i] if isinstance(non_tensor.get('ground_truth', ['']), list) else ''

            # Compute reward components
            task_reward = self._compute_task_reward(final_result, ground_truth)
            progress_reward = self._compute_progress_reward(trace) if self.enable_progress_rewards else 0.0
            efficiency_penalty = self._compute_efficiency_penalty(trace) if self.enable_efficiency_penalty else 0.0

            # Combine rewards based on mode
            if self.reward_mode == "sparse":
                total_reward = task_reward
            elif self.reward_mode == "dense":
                total_reward = task_reward + progress_reward - efficiency_penalty
            elif self.reward_mode == "hybrid":
                # Weighted combination
                total_reward = task_reward * 0.8 + (progress_reward - efficiency_penalty) * 0.2
            else:
                total_reward = task_reward

            # Assign reward to final token of response (standard for RL)
            valid_length = batch['attention_mask'][i].sum().item()
            if valid_length > 0:
                reward_tensor[i, valid_length - 1] = total_reward

            # Track for analysis
            reward_dict['task_rewards'].append(task_reward)
            reward_dict['progress_rewards'].append(progress_reward)
            reward_dict['efficiency_penalties'].append(efficiency_penalty)
            reward_dict['total_rewards'].append(total_reward)

        if return_dict:
            return reward_tensor, reward_dict
        return reward_tensor

    def _compute_task_reward(self, final_result: str, ground_truth: str) -> float:
        """
        Compute reward based on task success (answer correctness).

        Args:
            final_result: Agent's final answer
            ground_truth: Correct answer

        Returns:
            Reward value (typically 0.0 or 1.0 for binary success)
        """
        if not ground_truth:
            # No ground truth available - use heuristic
            return 1.0 if self._has_valid_answer_format(final_result) else 0.0

        # Use benchmark-specific evaluator if available
        if self.benchmark_evaluator:
            try:
                score = self.benchmark_evaluator(ground_truth, final_result)
                return float(score)
            except Exception as e:
                print(f"Warning: Benchmark evaluator failed: {e}")

        # Fallback: String matching
        return 1.0 if self._answers_match(ground_truth, final_result) else 0.0

    def _compute_progress_reward(self, trace: List[Dict[str, Any]]) -> float:
        """
        Compute reward for making progress through workflow.

        Gives small positive rewards for:
        - Successfully executing operators
        - Generating reasonable intermediate outputs
        - Moving toward solution

        Args:
            trace: Execution trace with steps

        Returns:
            Progress reward (small positive value)
        """
        if not trace:
            return 0.0

        progress_reward = 0.0

        # Reward for each successful operator execution
        successful_steps = sum(1 for step in trace if step.get('success', False))
        progress_reward += successful_steps * 0.1

        # Bonus for diverse operator usage (exploration)
        unique_operators = len(set(step.get('operator', '') for step in trace))
        if unique_operators >= 3:
            progress_reward += 0.15

        # Bonus for reaching conclusion indicators
        for step in trace:
            result = step.get('result', '').lower()
            if any(indicator in result for indicator in ['therefore', 'conclusion', 'final answer']):
                progress_reward += 0.2
                break

        return min(progress_reward, 0.5)  # Cap at 0.5

    def _compute_efficiency_penalty(self, trace: List[Dict[str, Any]]) -> float:
        """
        Compute penalty for inefficient execution.

        Penalizes:
        - Taking too many steps
        - Redundant operator usage
        - Failed executions

        Args:
            trace: Execution trace

        Returns:
            Efficiency penalty (positive value to subtract)
        """
        if not trace:
            return 0.0

        penalty = 0.0

        # Penalty for exceeding optimal path length
        num_steps = len(trace)
        if num_steps > self.optimal_path_length:
            excess_steps = num_steps - self.optimal_path_length
            penalty += excess_steps * 0.05

        # Penalty for failed operations
        failed_steps = sum(1 for step in trace if not step.get('success', True))
        penalty += failed_steps * 0.1

        # Penalty for redundant operators (same operator used consecutively)
        for i in range(1, len(trace)):
            if trace[i].get('operator') == trace[i-1].get('operator'):
                penalty += 0.05

        return min(penalty, 0.3)  # Cap at 0.3

    def _has_valid_answer_format(self, text: str) -> bool:
        """
        Check if text contains a properly formatted answer.

        Args:
            text: Text to check

        Returns:
            Whether text has valid answer format
        """
        # Common answer patterns
        patterns = [
            r'\\boxed\{[^}]+\}',  # LaTeX boxed notation
            r'<answer>[^<]+</answer>',  # XML answer tags
            r'(?:the answer is|therefore)[:\s]+\S+',  # Natural language answers
            r'(?:final answer|conclusion)[:\s]+\S+',
            r'####\s*\S+',  # GSM8K format
        ]

        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True

        return False

    def _answers_match(self, ground_truth: str, predicted: str) -> bool:
        """
        Check if predicted answer matches ground truth.

        Args:
            ground_truth: Correct answer
            predicted: Agent's prediction

        Returns:
            Whether answers match
        """
        # Extract answer from text if in structured format
        gt_extracted = self._extract_answer(ground_truth)
        pred_extracted = self._extract_answer(predicted)

        # Normalize both
        gt_norm = self._normalize_answer(gt_extracted)
        pred_norm = self._normalize_answer(pred_extracted)

        # Check various match conditions
        # 1. Exact match
        if gt_norm == pred_norm:
            return True

        # 2. Substring match
        if gt_norm in pred_norm or pred_norm in gt_norm:
            return True

        # 3. Numeric match (for math problems)
        try:
            gt_num = float(self._extract_number(gt_norm))
            pred_num = float(self._extract_number(pred_norm))
            # Allow small floating point differences
            if abs(gt_num - pred_num) < 1e-6:
                return True
        except (ValueError, TypeError):
            pass

        return False

    def _extract_answer(self, text: str) -> str:
        """
        Extract answer from structured text.

        Args:
            text: Text potentially containing structured answer

        Returns:
            Extracted answer string
        """
        # Try various extraction patterns
        patterns = [
            r'\\boxed\{([^}]+)\}',
            r'<answer>([^<]+)</answer>',
            r'####\s*(\S+)',
            r'(?:the answer is|therefore)[:\s]+(\S+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)

        # Return original if no pattern matched
        return text

    def _normalize_answer(self, text: str) -> str:
        """
        Normalize answer text for comparison.

        Args:
            text: Text to normalize

        Returns:
            Normalized text
        """
        # Convert to lowercase
        text = text.lower()

        # Remove extra whitespace
        text = ' '.join(text.split())

        # Remove common punctuation (but keep decimal points)
        text = re.sub(r'[,;:\"\']', '', text)

        # Remove articles and common words
        for word in ['the', 'a', 'an', 'is', 'are']:
            text = re.sub(r'\b' + word + r'\b', '', text)

        # Remove extra spaces again
        text = ' '.join(text.split())

        return text.strip()

    def _extract_number(self, text: str) -> str:
        """
        Extract numeric value from text.

        Args:
            text: Text containing number

        Returns:
            Numeric string
        """
        # Find first number (including decimals and negatives)
        match = re.search(r'-?\d+\.?\d*', text)
        if match:
            return match.group(0)
        raise ValueError(f"No number found in: {text}")


class BenchmarkRewardEvaluator:
    """
    Wrapper for dataset-specific benchmark evaluation functions.
    """

    def __init__(self, dataset_name: str):
        """
        Initialize evaluator for specific dataset.

        Args:
            dataset_name: Name of dataset (GSM8K, MATH, etc.)
        """
        self.dataset_name = dataset_name
        self.evaluator = self._load_evaluator()

    def _load_evaluator(self) -> Callable:
        """Load appropriate evaluator for dataset."""
        evaluators = {
            'GSM8K': self._evaluate_gsm8k,
            'MATH': self._evaluate_math,
            'HumanEval': self._evaluate_code,
            'MBPP': self._evaluate_code,
            'HotpotQA': self._evaluate_qa,
            'DROP': self._evaluate_drop,
        }

        return evaluators.get(self.dataset_name, self._evaluate_generic)

    def __call__(self, ground_truth: str, predicted: str) -> float:
        """Evaluate prediction against ground truth."""
        return self.evaluator(ground_truth, predicted)

    def _evaluate_gsm8k(self, ground_truth: str, predicted: str) -> float:
        """Evaluate GSM8K answer (numeric)."""
        try:
            # Extract numbers
            gt_num = self._extract_final_number(ground_truth)
            pred_num = self._extract_final_number(predicted)

            # Check if they match
            return 1.0 if abs(float(gt_num) - float(pred_num)) < 1e-3 else 0.0
        except:
            return 0.0

    def _evaluate_math(self, ground_truth: str, predicted: str) -> float:
        """Evaluate MATH answer (can be symbolic)."""
        # Try numeric comparison first
        try:
            return self._evaluate_gsm8k(ground_truth, predicted)
        except:
            pass

        # Fallback to string normalization
        gt_norm = self._normalize_math_expression(ground_truth)
        pred_norm = self._normalize_math_expression(predicted)

        return 1.0 if gt_norm == pred_norm else 0.0

    def _evaluate_code(self, ground_truth: str, predicted: str) -> float:
        """Evaluate code solutions (placeholder - requires execution)."""
        # This would require actually running test cases
        # For now, use simple string matching
        return 1.0 if ground_truth.strip() in predicted else 0.0

    def _evaluate_qa(self, ground_truth: str, predicted: str) -> float:
        """Evaluate QA answers (F1 score or exact match)."""
        # Normalize both
        gt_norm = self._normalize_qa_answer(ground_truth)
        pred_norm = self._normalize_qa_answer(predicted)

        # Exact match
        if gt_norm == pred_norm:
            return 1.0

        # Token-level F1
        gt_tokens = set(gt_norm.split())
        pred_tokens = set(pred_norm.split())

        if not gt_tokens or not pred_tokens:
            return 0.0

        common = gt_tokens & pred_tokens
        precision = len(common) / len(pred_tokens)
        recall = len(common) / len(gt_tokens)

        if precision + recall == 0:
            return 0.0

        f1 = 2 * precision * recall / (precision + recall)
        return f1

    def _evaluate_drop(self, ground_truth: str, predicted: str) -> float:
        """Evaluate DROP answers (number or span)."""
        # Try numeric first
        try:
            return self._evaluate_gsm8k(ground_truth, predicted)
        except:
            # Fall back to QA evaluation
            return self._evaluate_qa(ground_truth, predicted)

    def _evaluate_generic(self, ground_truth: str, predicted: str) -> float:
        """Generic evaluation (substring match)."""
        gt_norm = ground_truth.lower().strip()
        pred_norm = predicted.lower().strip()

        return 1.0 if gt_norm in pred_norm else 0.0

    @staticmethod
    def _extract_final_number(text: str) -> str:
        """Extract the final number from text."""
        # Look for #### format (GSM8K)
        match = re.search(r'####\s*(-?\d+\.?\d*)', text)
        if match:
            return match.group(1)

        # Look for last number in text
        numbers = re.findall(r'-?\d+\.?\d*', text)
        if numbers:
            return numbers[-1]

        raise ValueError(f"No number found in: {text}")

    @staticmethod
    def _normalize_math_expression(text: str) -> str:
        """Normalize mathematical expressions."""
        # Remove whitespace
        text = re.sub(r'\s+', '', text)

        # Extract from \boxed{} if present
        match = re.search(r'\\boxed\{([^}]+)\}', text)
        if match:
            text = match.group(1)

        return text.lower()

    @staticmethod
    def _normalize_qa_answer(text: str) -> str:
        """Normalize QA answers."""
        text = text.lower()
        # Remove articles
        text = re.sub(r'\b(a|an|the)\b', ' ', text)
        # Remove punctuation
        text = re.sub(r'[^\w\s]', ' ', text)
        # Collapse whitespace
        text = ' '.join(text.split())
        return text.strip()
