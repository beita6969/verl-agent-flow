"""
Enhanced Memory System for AgentFlow

Integrates verl-agent's step-independent memory management into AgentFlow,
enabling more efficient context usage for long-horizon agent tasks.
"""

import sys
import os
from typing import List, Dict, Any, Optional
from collections import deque

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AgentFlow'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../verl-agent'))


class AgentFlowEnhancedMemory:
    """
    Enhanced memory system for AgentFlow using verl-agent's approach.

    Key features:
    - Step-independent memory management
    - Configurable history window
    - Automatic summarization of older steps
    - Constant context length regardless of episode length
    - Selective memory retrieval based on relevance
    """

    def __init__(
        self,
        max_recent_steps: int = 3,
        max_total_history: int = 20,
        enable_summarization: bool = True,
        enable_selective_retrieval: bool = False,
    ):
        """
        Initialize enhanced memory.

        Args:
            max_recent_steps: Number of recent steps to keep in full detail
            max_total_history: Maximum total steps to remember
            enable_summarization: Whether to summarize older steps
            enable_selective_retrieval: Whether to retrieve relevant steps dynamically
        """
        self.max_recent_steps = max_recent_steps
        self.max_total_history = max_total_history
        self.enable_summarization = enable_summarization
        self.enable_selective_retrieval = enable_selective_retrieval

        # Storage
        self.full_history = deque(maxlen=max_total_history)
        self.recent_steps = deque(maxlen=max_recent_steps)
        self.step_count = 0

        # Summarization cache
        self.summary_cache = {}

    def add_step(
        self,
        step: int,
        tool: str,
        sub_goal: str,
        command: str,
        result: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Add a new step to memory.

        Args:
            step: Step number
            tool: Tool used
            sub_goal: Sub-goal for this step
            command: Command executed
            result: Result of execution
            metadata: Additional metadata
        """
        step_data = {
            'step': step,
            'tool': tool,
            'sub_goal': sub_goal,
            'command': command,
            'result': result,
            'metadata': metadata or {},
        }

        # Add to both storages
        self.full_history.append(step_data)
        self.recent_steps.append(step_data)
        self.step_count += 1

        # Invalidate summary cache when new step is added
        if self.enable_summarization:
            self.summary_cache.clear()

    def build_context(
        self,
        current_observation: str,
        include_summary: bool = True,
        max_context_length: Optional[int] = None
    ) -> str:
        """
        Build context string for model input.

        Args:
            current_observation: Current observation/query
            include_summary: Whether to include summary of older steps
            max_context_length: Optional maximum context length in tokens (approximate)

        Returns:
            Formatted context string
        """
        context_parts = []

        # Add current observation
        context_parts.append(f"## Current Observation\n{current_observation}\n")

        # Add recent steps in full detail
        if self.recent_steps:
            context_parts.append("## Recent Steps (Detailed)")
            for step_data in self.recent_steps:
                step_str = self._format_step_full(step_data)
                context_parts.append(step_str)

        # Add summary of older steps
        if include_summary and self.enable_summarization:
            older_steps_count = len(self.full_history) - len(self.recent_steps)
            if older_steps_count > 0:
                summary = self._get_summary()
                context_parts.append(f"\n## Earlier Progress Summary\n{summary}")

        # Add metadata
        context_parts.append(f"\n## Current Step: {self.step_count}")

        context = "\n".join(context_parts)

        # Optionally truncate to fit context length
        if max_context_length:
            context = self._truncate_to_length(context, max_context_length)

        return context

    def _format_step_full(self, step_data: Dict[str, Any]) -> str:
        """Format a step in full detail."""
        step_num = step_data['step']
        tool = step_data['tool']
        sub_goal = step_data['sub_goal']
        result = step_data['result']

        # Truncate long results
        result_preview = result[:200] + "..." if len(result) > 200 else result

        return f"""
**Step {step_num}**
- Tool: {tool}
- Sub-goal: {sub_goal}
- Result: {result_preview}
"""

    def _get_summary(self) -> str:
        """Get or generate summary of older steps."""
        # Check cache
        cache_key = f"summary_{len(self.full_history)}_{len(self.recent_steps)}"
        if cache_key in self.summary_cache:
            return self.summary_cache[cache_key]

        # Get older steps (excluding recent)
        older_steps = list(self.full_history)[:-self.max_recent_steps] if len(self.full_history) > self.max_recent_steps else []

        if not older_steps:
            return "(No earlier steps)"

        # Generate summary
        summary = self._summarize_steps(older_steps)

        # Cache for reuse
        self.summary_cache[cache_key] = summary

        return summary

    def _summarize_steps(self, steps: List[Dict[str, Any]]) -> str:
        """
        Generate a concise summary of steps.

        Args:
            steps: List of step data dictionaries

        Returns:
            Summary string
        """
        if not steps:
            return "(No steps to summarize)"

        # Extract key information
        tools_used = [step['tool'] for step in steps]
        unique_tools = list(dict.fromkeys(tools_used))  # Preserve order

        # Create summary
        summary_parts = []

        # Overview
        summary_parts.append(f"Executed {len(steps)} steps using tools: {', '.join(unique_tools)}")

        # Key milestones (first and last step of each tool)
        tool_milestones = {}
        for step in steps:
            tool = step['tool']
            if tool not in tool_milestones:
                tool_milestones[tool] = {'first': step, 'count': 0}
            tool_milestones[tool]['last'] = step
            tool_milestones[tool]['count'] += 1

        summary_parts.append("\nKey Milestones:")
        for tool, info in tool_milestones.items():
            first_goal = info['first']['sub_goal'][:50]
            count = info['count']
            summary_parts.append(f"- {tool} (×{count}): Started with \"{first_goal}...\"")

        return "\n".join(summary_parts)

    def get_recent_actions(self, n: int = 3) -> List[Dict[str, Any]]:
        """
        Get the N most recent actions.

        Args:
            n: Number of recent actions to retrieve

        Returns:
            List of recent step data
        """
        return list(self.recent_steps)[-n:]

    def get_tool_usage_stats(self) -> Dict[str, int]:
        """Get statistics on tool usage."""
        tool_counts = {}

        for step_data in self.full_history:
            tool = step_data['tool']
            tool_counts[tool] = tool_counts.get(tool, 0) + 1

        return tool_counts

    def search_relevant_steps(
        self,
        query: str,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant steps based on query (simple keyword matching).

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of relevant step data
        """
        query_terms = set(query.lower().split())

        # Score each step by keyword overlap
        scored_steps = []

        for step_data in self.full_history:
            # Create searchable text from step
            searchable = f"{step_data['tool']} {step_data['sub_goal']} {step_data['result']}".lower()
            search_terms = set(searchable.split())

            # Compute overlap
            overlap = len(query_terms & search_terms)

            if overlap > 0:
                scored_steps.append((overlap, step_data))

        # Sort by score and return top-k
        scored_steps.sort(key=lambda x: -x[0])
        return [step for _, step in scored_steps[:top_k]]

    def _truncate_to_length(self, text: str, max_length: int) -> str:
        """
        Truncate text to approximate token length.

        Args:
            text: Text to truncate
            max_length: Maximum length in tokens (approximate as words * 1.3)

        Returns:
            Truncated text
        """
        # Rough approximation: 1 token ≈ 0.75 words
        max_words = int(max_length * 0.75)

        words = text.split()
        if len(words) <= max_words:
            return text

        # Truncate and add indicator
        truncated_words = words[:max_words]
        return " ".join(truncated_words) + "\n\n(Context truncated to fit length limit...)"

    def clear(self):
        """Clear all memory."""
        self.full_history.clear()
        self.recent_steps.clear()
        self.step_count = 0
        self.summary_cache.clear()

    def __len__(self):
        """Return number of steps in memory."""
        return len(self.full_history)

    def to_list(self) -> List[Dict[str, Any]]:
        """Convert memory to list format (compatible with original AgentFlow)."""
        return list(self.full_history)


class AgentFlowMemoryAdapter:
    """
    Adapter to integrate EnhancedMemory into AgentFlow's existing memory interface.
    """

    def __init__(
        self,
        max_recent_steps: int = 3,
        max_total_history: int = 20,
        enable_summarization: bool = True
    ):
        """Initialize adapter with enhanced memory."""
        self.enhanced_memory = AgentFlowEnhancedMemory(
            max_recent_steps=max_recent_steps,
            max_total_history=max_total_history,
            enable_summarization=enable_summarization
        )

    def add_memory(self, step: int, tool: str, sub_goal: str, command: str, result: str):
        """Add to memory (compatible with AgentFlow's Memory.add_memory)."""
        self.enhanced_memory.add_step(
            step=step,
            tool=tool,
            sub_goal=sub_goal,
            command=command,
            result=result
        )

    def get_memory(self, recent_only: bool = False) -> List[tuple]:
        """
        Get memory in AgentFlow's format (list of tuples).

        Args:
            recent_only: If True, return only recent steps

        Returns:
            List of (step, tool, sub_goal, command, result) tuples
        """
        if recent_only:
            steps = self.enhanced_memory.get_recent_actions()
        else:
            steps = list(self.enhanced_memory.full_history)

        return [
            (s['step'], s['tool'], s['sub_goal'], s['command'], s['result'])
            for s in steps
        ]

    def build_prompt_context(self, current_query: str, include_summary: bool = True) -> str:
        """Build context for prompt."""
        return self.enhanced_memory.build_context(
            current_observation=current_query,
            include_summary=include_summary
        )

    def clear(self):
        """Clear memory."""
        self.enhanced_memory.clear()

    @property
    def history(self):
        """Property for backward compatibility."""
        return self.get_memory()


def upgrade_agentflow_memory(agentflow_solver):
    """
    Upgrade an existing AgentFlow Solver instance to use enhanced memory.

    Args:
        agentflow_solver: Instance of AgentFlow's Solver class

    Example:
        >>> from agentflow.agentflow import Solver
        >>> solver = Solver(...)
        >>> upgrade_agentflow_memory(solver)
    """
    # Replace the memory instance
    old_memory = agentflow_solver.memory

    new_memory = AgentFlowMemoryAdapter(
        max_recent_steps=3,
        max_total_history=20,
        enable_summarization=True
    )

    # Copy existing history if any
    if hasattr(old_memory, 'history') and old_memory.history:
        for item in old_memory.history:
            if len(item) >= 5:
                step, tool, sub_goal, command, result = item[:5]
                new_memory.add_memory(step, tool, sub_goal, command, result)

    # Replace memory
    agentflow_solver.memory = new_memory

    print("✓ AgentFlow Solver upgraded with enhanced memory")
    print(f"  - Recent steps window: 3")
    print(f"  - Total history capacity: 20")
    print(f"  - Automatic summarization: Enabled")


def main():
    """Demo and testing."""
    print("Enhanced Memory Demo\n" + "=" * 60)

    # Create enhanced memory
    memory = AgentFlowEnhancedMemory(
        max_recent_steps=3,
        max_total_history=10,
        enable_summarization=True
    )

    # Simulate agent execution
    steps = [
        (0, "Python_Coder", "Calculate sum", "sum([1,2,3])", "Result: 6"),
        (1, "Python_Coder", "Calculate product", "prod([2,3,4])", "Result: 24"),
        (2, "Google_Search", "Search definition", "search('algorithm')", "Found 10 results"),
        (3, "Python_Coder", "Process results", "len(results)", "Result: 10"),
        (4, "Google_Search", "Refine search", "search('sorting algorithm')", "Found 5 results"),
        (5, "Python_Coder", "Final calculation", "5 + 10", "Result: 15"),
    ]

    for step, tool, goal, cmd, result in steps:
        memory.add_step(step, tool, goal, cmd, result)
        print(f"Added step {step}: {tool} - {goal}")

    # Build context
    print("\n" + "=" * 60)
    print("Context Generation\n")

    context = memory.build_context(
        current_observation="Now summarize all findings",
        include_summary=True
    )

    print(context)

    print("\n" + "=" * 60)
    print("Tool Usage Statistics\n")
    print(memory.get_tool_usage_stats())


if __name__ == "__main__":
    main()
