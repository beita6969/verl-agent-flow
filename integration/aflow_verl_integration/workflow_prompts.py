"""
Workflow-aware Prompting System for verl-agent

Generates structured prompts that guide agents through workflow execution,
incorporating workflow structure, execution history, and available operators.
"""

from typing import Dict, List, Any, Optional


class AFlowWorkflowPrompt:
    """
    Generates prompts for workflow execution that are optimized for RL training.

    Key features:
    - Structured format for consistent parsing
    - Context-aware guidance based on workflow state
    - Memory-efficient history summarization
    - Clear action space definition
    """

    @staticmethod
    def system_prompt(
        dataset_name: str,
        workflow_description: str = "",
        available_operators: Optional[List[str]] = None
    ) -> str:
        """
        Generate system prompt that establishes the agent's role and capabilities.

        Args:
            dataset_name: Name of the dataset (GSM8K, MATH, etc.)
            workflow_description: Description of the workflow structure
            available_operators: List of available operators

        Returns:
            System prompt string
        """
        operators_str = ", ".join(available_operators) if available_operators else "Generate, Format, Review, Revise, Ensemble, Test, Programmer"

        prompt = f"""You are an AI agent designed to solve {dataset_name} problems using a structured workflow approach.

## Your Role
You execute problem-solving workflows by selecting and applying operators at each step. Each operator performs a specific function in the solution process.

## Workflow Structure
{workflow_description if workflow_description else "You will work through the problem step-by-step, choosing the most appropriate operator at each stage."}

## Available Operators
{operators_str}

Each operator has specific capabilities:
- **Generate**: Produces initial solutions or intermediate outputs
- **Format**: Structures and organizes information
- **Review**: Analyzes and checks work for errors
- **Revise**: Improves and corrects previous outputs
- **Ensemble**: Combines multiple approaches
- **Test**: Validates solutions with examples
- **Programmer**: Executes code-based solutions

## Your Task
For each step:
1. Analyze the current problem state and execution history
2. Choose the most appropriate operator
3. Provide clear input for that operator
4. Continue until you reach a final answer

## Response Format
Always respond with:
<operator>OperatorName</operator>
<input>
Your detailed input to the operator
</input>

Be strategic in your operator choices to solve problems efficiently and accurately.
"""
        return prompt

    @staticmethod
    def step_prompt(
        problem: str,
        current_step: int,
        max_steps: int,
        execution_trace: List[Dict[str, Any]],
        available_operators: List[str],
        dataset_hints: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Generate prompt for a specific workflow step.

        Args:
            problem: The problem to solve
            current_step: Current step number
            max_steps: Maximum allowed steps
            execution_trace: History of previous steps
            available_operators: List of operators that can be used
            dataset_hints: Optional hints specific to the dataset

        Returns:
            Step prompt string
        """
        # Format execution history
        history_str = AFlowWorkflowPrompt._format_execution_history(execution_trace)

        # Add dataset-specific hints
        hints_str = ""
        if dataset_hints:
            hints_str = "\n## Dataset-Specific Hints\n"
            for key, value in dataset_hints.items():
                hints_str += f"- {key}: {value}\n"

        prompt = f"""## Problem
{problem}

## Progress
Step {current_step}/{max_steps}

## Execution History
{history_str}

{hints_str}

## Available Operators
{", ".join(available_operators)}

## Your Next Action
Based on the problem and execution history, what operator should you apply next?

Provide your response in this format:
<operator>OperatorName</operator>
<input>
Your input to the operator (be specific and detailed)
</input>
"""
        return prompt

    @staticmethod
    def _format_execution_history(trace: List[Dict[str, Any]], max_recent: int = 3) -> str:
        """
        Format execution history in a concise, readable way.

        Args:
            trace: List of execution steps
            max_recent: Number of recent steps to show in detail

        Returns:
            Formatted history string
        """
        if not trace:
            return "(No steps executed yet - this is the first step)"

        # Show summary of older steps
        summary = []

        if len(trace) > max_recent:
            older_steps = trace[:-max_recent]
            summary.append(f"### Earlier Steps (Summary)")
            summary.append(f"Executed {len(older_steps)} steps using operators: {', '.join(set(s['operator'] for s in older_steps))}")
            summary.append("")

        # Show recent steps in detail
        if trace:
            recent_steps = trace[-max_recent:]
            summary.append(f"### Recent Steps (Detailed)")

            for step in recent_steps:
                step_num = step['step']
                operator = step['operator']
                success = "✓" if step.get('success', True) else "✗"
                result_preview = step['result'][:150]

                if len(step['result']) > 150:
                    result_preview += "..."

                summary.append(f"**Step {step_num}** [{success}] {operator}:")
                summary.append(f"  Result: {result_preview}")
                summary.append("")

        return "\n".join(summary)

    @staticmethod
    def final_answer_prompt(
        problem: str,
        execution_trace: List[Dict[str, Any]]
    ) -> str:
        """
        Generate prompt for extracting final answer from execution trace.

        Args:
            problem: Original problem
            execution_trace: Complete execution history

        Returns:
            Final answer extraction prompt
        """
        # Get all results
        results = [step['result'] for step in execution_trace]
        combined_results = "\n\n---\n\n".join(results)

        prompt = f"""## Problem
{problem}

## Workflow Execution Results
{combined_results}

## Task
Based on the workflow execution above, provide the final answer to the problem.

Extract or synthesize the answer in the appropriate format for this problem type.

For math problems, use: The answer is <answer>.
For code problems, provide the final code.
For reasoning problems, provide the conclusion.

Your response:
"""
        return prompt

    @staticmethod
    def get_dataset_hints(dataset_name: str) -> Dict[str, str]:
        """
        Get dataset-specific hints and guidance.

        Args:
            dataset_name: Name of the dataset

        Returns:
            Dictionary of hints
        """
        hints = {
            "GSM8K": {
                "format": "Math word problems requiring multi-step arithmetic",
                "strategy": "Break down into smaller steps, show calculations",
                "answer_format": "Provide final numerical answer",
            },
            "MATH": {
                "format": "Competition-level math problems across various topics",
                "strategy": "Use formal mathematical reasoning, show work",
                "answer_format": "Use \\boxed{answer} notation",
            },
            "HumanEval": {
                "format": "Python function completion tasks",
                "strategy": "Write clean, efficient code with edge cases",
                "answer_format": "Complete function implementation",
            },
            "MBPP": {
                "format": "Python programming problems",
                "strategy": "Test-driven approach, consider constraints",
                "answer_format": "Working Python code",
            },
            "HotpotQA": {
                "format": "Multi-hop question answering",
                "strategy": "Break into sub-questions, gather facts progressively",
                "answer_format": "Concise factual answer",
            },
            "DROP": {
                "format": "Reading comprehension with discrete reasoning",
                "strategy": "Extract relevant information, perform required operations",
                "answer_format": "Direct answer from text or calculated",
            },
        }

        return hints.get(dataset_name, {
            "format": "General problem-solving task",
            "strategy": "Apply systematic reasoning",
            "answer_format": "Clear, complete answer",
        })

    @staticmethod
    def operator_selection_prompt(
        problem: str,
        previous_result: str,
        available_operators: List[str],
        operator_descriptions: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Generate focused prompt for operator selection.

        Args:
            problem: Original problem
            previous_result: Result from previous step
            available_operators: Operators that can be chosen
            operator_descriptions: Detailed operator descriptions

        Returns:
            Operator selection prompt
        """
        # Default operator descriptions
        default_descriptions = {
            "Generate": "Create new content, solutions, or intermediate outputs",
            "Format": "Structure, organize, or reformat information",
            "Review": "Analyze, check, and identify issues in previous work",
            "Revise": "Improve, correct, or refine previous outputs",
            "Ensemble": "Combine multiple approaches or results",
            "Test": "Validate solutions with test cases or examples",
            "Programmer": "Execute code-based computations or solutions",
        }

        descriptions = operator_descriptions or default_descriptions

        # Build operator list with descriptions
        operator_list = []
        for op in available_operators:
            desc = descriptions.get(op, "No description available")
            operator_list.append(f"- **{op}**: {desc}")

        operator_str = "\n".join(operator_list)

        prompt = f"""## Problem
{problem}

## Current State
Previous step produced:
{previous_result[:300]}{'...' if len(previous_result) > 300 else ''}

## Choose Next Operator
{operator_str}

Which operator should be applied next, and what input should it receive?

<operator>OperatorName</operator>
<input>
Specific input for the operator
</input>
"""
        return prompt

    @staticmethod
    def error_recovery_prompt(
        problem: str,
        failed_operator: str,
        error_message: str,
        execution_trace: List[Dict[str, Any]]
    ) -> str:
        """
        Generate prompt for recovering from operator execution errors.

        Args:
            problem: Original problem
            failed_operator: Operator that failed
            error_message: Error message from failure
            execution_trace: Execution history

        Returns:
            Error recovery prompt
        """
        prompt = f"""## Problem
{problem}

## Error Occurred
The operator **{failed_operator}** encountered an error:
```
{error_message}
```

## Execution History Before Error
{AFlowWorkflowPrompt._format_execution_history(execution_trace)}

## Recovery Action
Choose a different operator or adjust your approach to work around this error.

<operator>OperatorName</operator>
<input>
Your recovery strategy
</input>
"""
        return prompt


class PromptTemplate:
    """
    Template-based prompt generation for consistency and reusability.
    """

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.dataset_hints = AFlowWorkflowPrompt.get_dataset_hints(dataset_name)

    def format_step_prompt(self, problem: str, step: int, max_steps: int, trace: List[Dict]) -> str:
        """Generate step prompt using templates."""
        return AFlowWorkflowPrompt.step_prompt(
            problem=problem,
            current_step=step,
            max_steps=max_steps,
            execution_trace=trace,
            available_operators=[
                "Generate", "Format", "Review", "Revise",
                "Ensemble", "Test", "Programmer"
            ],
            dataset_hints=self.dataset_hints
        )

    def format_system_prompt(self, workflow_description: str = "") -> str:
        """Generate system prompt using templates."""
        return AFlowWorkflowPrompt.system_prompt(
            dataset_name=self.dataset_name,
            workflow_description=workflow_description
        )
