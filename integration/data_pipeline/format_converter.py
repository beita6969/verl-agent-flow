"""
Format Converter

Converts between different dataset formats:
- verl-agent format (Parquet with prompts)
- AFlow format (JSONL)
- AgentFlow format (Parquet with specific fields)
- Standard formats for evaluation
"""

import pandas as pd
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from enum import Enum


class DatasetFormat(Enum):
    """Supported dataset formats."""
    VERL = "verl"  # verl-agent training format
    AFLOW = "aflow"  # AFlow benchmark format
    AGENTFLOW = "agentflow"  # AgentFlow training format
    STANDARD = "standard"  # Generic Q&A format


class FormatConverter:
    """
    Converts datasets between different formats.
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
        """
        Convert dataset from one format to another.

        Args:
            input_path: Input file path
            output_path: Output file path
            source_format: Source format
            target_format: Target format
            task_type: Task type (math, qa, code, etc.)
        """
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
            # Parquet format
            df = pd.read_parquet(path)
            return df.to_dict('records')

        elif format == DatasetFormat.AFLOW:
            # JSONL format
            data = []
            with open(path, 'r') as f:
                for line in f:
                    data.append(json.loads(line))
            return data

        elif format == DatasetFormat.AGENTFLOW:
            # Parquet with specific structure
            df = pd.read_parquet(path)
            return df.to_dict('records')

        elif format == DatasetFormat.STANDARD:
            # Try both JSON and Parquet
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

        if format == DatasetFormat.VERL:
            # Save as Parquet
            df = pd.DataFrame(data)
            df.to_parquet(path, engine='pyarrow', index=False)

        elif format == DatasetFormat.AFLOW:
            # Save as JSONL
            with open(path, 'w') as f:
                for item in data:
                    f.write(json.dumps(item) + '\n')

        elif format == DatasetFormat.AGENTFLOW:
            # Save as Parquet
            df = pd.DataFrame(data)
            df.to_parquet(path, engine='pyarrow', index=False)

        elif format == DatasetFormat.STANDARD:
            # Save as JSON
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
        """Convert standard format to verl-agent format."""
        converted = []

        for idx, item in enumerate(data):
            # Extract question and answer
            question = item.get('question') or item.get('problem') or item.get('prompt')
            answer = item.get('answer') or item.get('solution') or item.get('output')

            if not question:
                continue

            # Build prompt
            system_prompt = self._get_system_prompt(task_type)
            user_prompt = self._format_question(question, task_type)

            verl_item = {
                'data_source': 'converted',
                'prompt': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': str(answer) if answer else ''
                },
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'original': item
                }
            }

            converted.append(verl_item)

        return converted

    def _standard_to_agentflow(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert standard format to AgentFlow format."""
        converted = []

        for idx, item in enumerate(data):
            question = item.get('question') or item.get('problem') or item.get('prompt')
            answer = item.get('answer') or item.get('solution') or item.get('output')

            if not question:
                continue

            # Add AgentFlow instruction tags
            formatted_question = f"{question}\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags."

            agentflow_item = {
                'id': idx,
                'question': formatted_question,
                'chain': '',  # Filled during rollout
                'result': str(answer) if answer else '',
                'source': 'converted',
                'extra_info': {
                    'ground_truth': str(answer) if answer else '',
                    'idx': idx,
                    'task_type': task_type
                }
            }

            converted.append(agentflow_item)

        return converted

    def _verl_to_agentflow(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert verl format to AgentFlow format."""
        converted = []

        for idx, item in enumerate(data):
            # Extract prompt
            prompt = item.get('prompt', [])
            user_message = next((m['content'] for m in prompt if m['role'] == 'user'), '')

            # Extract ground truth
            reward_model = item.get('reward_model', {})
            ground_truth = reward_model.get('ground_truth', '')

            # Add instruction tags
            question = f"{user_message}\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags."

            agentflow_item = {
                'id': idx,
                'question': question,
                'chain': '',
                'result': ground_truth,
                'source': item.get('data_source', 'verl'),
                'extra_info': {
                    'ground_truth': ground_truth,
                    'idx': idx,
                    'task_type': task_type,
                    'original_prompt': prompt
                }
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

            system_prompt = self._get_system_prompt(task_type)
            user_prompt = self._format_question(question, task_type)

            verl_item = {
                'data_source': 'aflow',
                'prompt': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': str(answer)
                },
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'original': item
                }
            }

            converted.append(verl_item)

        return converted

    def _agentflow_to_verl(self, data: List[Dict], task_type: str) -> List[Dict]:
        """Convert AgentFlow format to verl format."""
        converted = []

        for idx, item in enumerate(data):
            question = item.get('question', '')
            result = item.get('result', '')

            # Remove AgentFlow instruction tags if present
            question = question.replace('\n\nWhen ready, output the final answer enclosed in <answer> and </answer> tags.', '')

            system_prompt = self._get_system_prompt(task_type)
            user_prompt = self._format_question(question, task_type)

            verl_item = {
                'data_source': 'agentflow',
                'prompt': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}
                ],
                'ability': task_type,
                'reward_model': {
                    'style': 'rule',
                    'ground_truth': result
                },
                'extra_info': {
                    'split': 'train',
                    'index': idx,
                    'original': item
                }
            }

            converted.append(verl_item)

        return converted

    def _get_system_prompt(self, task_type: str) -> str:
        """Get appropriate system prompt for task type."""
        prompts = {
            'math': "You are a helpful math expert. Solve the problem step by step and provide the final answer.",
            'qa': "You are a helpful assistant. Answer the question accurately and concisely.",
            'code': "You are an expert programmer. Write clean, efficient code that solves the problem.",
            'alignment': "You are a helpful, harmless, and honest AI assistant.",
            'general': "You are a helpful AI assistant."
        }

        return prompts.get(task_type, prompts['general'])

    def _format_question(self, question: str, task_type: str) -> str:
        """Format question with task-specific instructions."""
        instructions = {
            'math': "Let's think step by step and output the final answer after \"####\".",
            'qa': "Provide a clear and accurate answer.",
            'code': "Write the complete code solution.",
        }

        instruction = instructions.get(task_type, '')

        if instruction:
            return f"{question}\n\n{instruction}"
        return question


def main():
    """CLI for format converter."""
    import argparse

    parser = argparse.ArgumentParser(description="Convert dataset formats")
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

    converter = FormatConverter()
    converter.convert(
        input_path=args.input,
        output_path=args.output,
        source_format=DatasetFormat(args.source_format),
        target_format=DatasetFormat(args.target_format),
        task_type=args.task_type
    )


if __name__ == "__main__":
    main()
