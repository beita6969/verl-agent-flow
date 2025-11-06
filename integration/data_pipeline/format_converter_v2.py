"""
Format Converter V2 - FIXED VERSION

Fixes critical issues:
- Issue 1.1: Removed system role (only user role in prompts)
- Issue 1.2: Added required extra_info fields (answer, question)
- Issue 1.3: Match exact verl-agent instruction format
- Issue 5.2: Fixed AgentFlow field names (idx, answer as list, etc.)
"""

import pandas as pd
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from enum import Enum


class DatasetFormat(Enum):
    """Supported dataset formats."""
    VERL = "verl"
    AFLOW = "aflow"
    AGENTFLOW = "agentflow"
    STANDARD = "standard"


class FormatConverterV2:
    """
    FIXED FORMAT CONVERTER - Matches actual verl-agent and AgentFlow formats.
    """

    def __init__(self):
        pass

    def convert(
        self,
        input_path: str,
        output_path: str,
        source_format: DatasetFormat,
        target_format: DatasetFormat,
        task_type: str = "general"
    ):
        """Convert dataset from one format to another."""
        print(f"Converting {source_format.value} → {target_format.value}")

        # Load data
        data = self._load_data(input_path, source_format)
        print(f"Loaded {len(data)} samples")

        # Convert
        converted = self._convert_format(
            data,
            source_format,
            target_format,
            task_type
        )
        print(f"Converted to {len(converted)} samples")

        # Save
        self._save_data(converted, output_path, target_format)
        print(f"Saved to {output_path}")

    def _load_data(self, path: str, format: DatasetFormat) -> List[Dict]:
        """Load data in specified format."""
        path = Path(path)

        if format == DatasetFormat.VERL:
            df = pd.read_parquet(path)
            return df.to_dict('records')
        elif format == DatasetFormat.AFLOW:
            data = []
            with open(path, 'r') as f:
                for line in f:
                    data.append(json.loads(line))
            return data
        elif format == DatasetFormat.AGENTFLOW:
            df = pd.read_parquet(path)
            return df.to_dict('records')
        elif format == DatasetFormat.STANDARD:
            if path.suffix == '.json':
                with open(path, 'r') as f:
                    return json.load(f)
            else:
                df = pd.read_parquet(path)
                return df.to_dict('records')

        raise ValueError(f"Unknown format: {format}")

    def _save_data(self, data: List[Dict], path: str, format: DatasetFormat):
        """Save data in specified format."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if format == DatasetFormat.VERL or format == DatasetFormat.AGENTFLOW:
            df = pd.DataFrame(data)
            df.to_parquet(path, engine='pyarrow', index=False)
        elif format == DatasetFormat.AFLOW:
            with open(path, 'w') as f:
                for item in data:
                    f.write(json.dumps(item) + '\n')
        elif format == DatasetFormat.STANDARD:
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)

    def _convert_format(
        self,
        data: List[Dict],
        source: DatasetFormat,
        target: DatasetFormat,
        task_type: str
    ) -> List[Dict]:
        """Convert data from source to target format."""
        converters = {
            (DatasetFormat.STANDARD, DatasetFormat.VERL): self._standard_to_verl,
            (DatasetFormat.STANDARD, DatasetFormat.AGENTFLOW): self._standard_to_agentflow,
            (DatasetFormat.VERL, DatasetFormat.AGENTFLOW): self._verl_to_agentflow,
            (DatasetFormat.AFLOW, DatasetFormat.VERL): self._aflow_to_verl,
            (DatasetFormat.AGENTFLOW, DatasetFormat.VERL): self._agentflow_to_verl,
        }

        converter_key = (source, target)
        if converter_key in converters:
            return converters[converter_key](data, task_type)
        else:
            raise ValueError(f"Conversion not supported: {source} → {target}")

    def _standard_to_verl(self, data: List[Dict], task_type: str) -> List[Dict]:
        """
        Convert standard format to verl-agent format.

        FIXED: Matches exact verl-agent format from gsm8k.py, math_dataset.py
        """
        converted = []

        for idx, item in enumerate(data):
            # Extract question and answer
            question = item.get('question') or item.get('problem') or item.get('prompt')
            answer = item.get('answer') or item.get('solution') or item.get('output')

            if not question:
                continue

            # Format question with task-specific instruction
            # Match verl-agent's exact format (gsm8k.py:49-50)
            formatted_question = self._format_question_verl_style(question, task_type)

            # FIXED Issue 1.1: Only user role, NO system role
            # This matches verl-agent/examples/data_preprocess/gsm8k.py:62-66
            verl_item = {
                'data_source': 'converted',
                'prompt': [
                    {
                        'role': 'user',
                        'content': formatted_question
                    }
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': str(answer) if answer else ''
                },
                # FIXED Issue 1.2: Add required fields matching gsm8k.py:70-75
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'answer': str(answer) if answer else '',      # ✓ Required for validation
                    'question': str(question),                     # ✓ Required for reward computation
                }
            }

            converted.append(verl_item)

        return converted

    def _format_question_verl_style(self, question: str, task_type: str) -> str:
        """
        Format question matching verl-agent's exact style.

        Based on verl-agent/examples/data_preprocess/gsm8k.py:49-50
        """
        instructions = {
            'math': 'Let\'s think step by step and output the final answer after "####".',
            'qa': '',  # No special instruction for QA
            'code': '',  # Code has prompt already
        }

        instruction = instructions.get(task_type, '')

        if instruction:
            # Append instruction to question (verl-agent style)
            return f"{question} {instruction}"
        return question

    def _standard_to_agentflow(self, data: List[Dict], task_type: str) -> List[Dict]:
        """
        Convert standard format to AgentFlow format.

        FIXED Issue 5.2: Match exact AgentFlow test data schema
        """
        converted = []

        for idx, item in enumerate(data):
            question = item.get('question') or item.get('problem') or item.get('prompt')
            answer = item.get('answer') or item.get('solution') or item.get('output')

            if not question:
                continue

            # Add AgentFlow instruction tags
            formatted_question = f"{question}\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags."

            # FIXED: Match exact AgentFlow schema from test data
            agentflow_item = {
                'idx': idx,                          # ✓ Use 'idx' not 'id'
                'question': formatted_question,
                'answer': [str(answer)] if answer else [],  # ✓ List, not string
                'gen_text_store': '',                # ✓ Required field
                'pid': str(idx),                     # ✓ Required field
                'query': formatted_question,         # ✓ Required field (same as question)
                'image': None,                       # ✓ Required field for multi-modal
            }

            converted.append(agentflow_item)

        return converted

    def _verl_to_agentflow(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert verl format to AgentFlow format."""
        converted = []

        for idx, item in enumerate(data):
            # Extract prompt from verl format
            prompt = item.get('prompt', [])
            user_message = next((m['content'] for m in prompt if m['role'] == 'user'), '')

            # Extract ground truth
            reward_model = item.get('reward_model', {})
            ground_truth = reward_model.get('ground_truth', '')

            # Add instruction tags
            question = f"{user_message}\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags."

            # FIXED: Match exact AgentFlow schema
            agentflow_item = {
                'idx': idx,
                'question': question,
                'answer': [ground_truth] if ground_truth else [],  # ✓ List
                'gen_text_store': '',
                'pid': str(idx),
                'query': question,
                'image': None,
            }

            converted.append(agentflow_item)

        return converted

    def _aflow_to_verl(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert AFlow format to verl-agent format."""
        converted = []

        for idx, item in enumerate(data):
            # AFlow format varies by dataset
            if 'question' in item:
                question = item['question']
                answer = item.get('answer', '')
            elif 'problem' in item:
                question = item['problem']
                answer = item.get('solution', '')
            elif 'prompt' in item:
                question = item['prompt']
                answer = item.get('canonical_solution', '')
            else:
                continue

            formatted_question = self._format_question_verl_style(question, task_type)

            # FIXED: Correct verl format
            verl_item = {
                'data_source': 'aflow',
                'prompt': [
                    {
                        'role': 'user',  # ✓ Only user role
                        'content': formatted_question
                    }
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': str(answer)
                },
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'answer': str(answer),        # ✓ Required
                    'question': str(question),    # ✓ Required
                }
            }

            converted.append(verl_item)

        return converted

    def _agentflow_to_verl(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert AgentFlow format to verl format."""
        converted = []

        for idx, item in enumerate(data):
            question = item.get('question', '')
            # AgentFlow stores answer as list
            answer_list = item.get('answer', [])
            result = answer_list[0] if answer_list else ''

            # Remove AgentFlow instruction tags if present
            question = question.replace('\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags.', '')

            formatted_question = self._format_question_verl_style(question, task_type)

            # FIXED: Correct verl format
            verl_item = {
                'data_source': 'agentflow',
                'prompt': [
                    {
                        'role': 'user',  # ✓ Only user
                        'content': formatted_question
                    }
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': result
                },
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'answer': result,             # ✓ Required
                    'question': question,         # ✓ Required
                }
            }

            converted.append(verl_item)

        return converted


def main():
    """CLI for format converter V2."""
    import argparse

    parser = argparse.ArgumentParser(description="Convert dataset formats (V2 - FIXED)")
    parser.add_argument('--input', required=True, help='Input file path')
    parser.add_argument('--output', required=True, help='Output file path')
    parser.add_argument(
        '--source-format',
        required=True,
        choices=['verl', 'aflow', 'agentflow', 'standard']
    )
    parser.add_argument(
        '--target-format',
        required=True,
        choices=['verl', 'aflow', 'agentflow', 'standard']
    )
    parser.add_argument(
        '--task-type',
        default='general',
        help='Task type (math, qa, code, etc.)'
    )

    args = parser.parse_args()

    converter = FormatConverterV2()
    converter.convert(
        input_path=args.input,
        output_path=args.output,
        source_format=DatasetFormat(args.source_format),
        target_format=DatasetFormat(args.target_format),
        task_type=args.task_type
    )


if __name__ == "__main__":
    main()
