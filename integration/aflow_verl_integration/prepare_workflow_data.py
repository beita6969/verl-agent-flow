"""
Data Preparation Script for AFlow-verl Integration

Converts AFlow benchmark data into verl-compatible format for training.
Supports GSM8K, MATH, HumanEval, MBPP, HotpotQA, and DROP datasets.
"""

import json
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AFlow'))


class AFlowDataPreparator:
    """Prepares AFlow data for verl-agent training."""

    def __init__(self, dataset_name: str, aflow_root: str = "../../AFlow"):
        """
        Initialize data preparator.

        Args:
            dataset_name: Name of dataset (GSM8K, MATH, etc.)
            aflow_root: Root directory of AFlow repository
        """
        self.dataset_name = dataset_name
        self.aflow_root = Path(aflow_root)
        self.data_dir = self.aflow_root / "data" / dataset_name

    def prepare_dataset(
        self,
        split: str = "train",
        output_path: Optional[str] = None,
        max_samples: Optional[int] = None
    ) -> str:
        """
        Prepare dataset for verl training.

        Args:
            split: Dataset split ("train", "val", "test")
            output_path: Where to save prepared data
            max_samples: Maximum number of samples to include

        Returns:
            Path to prepared data file
        """
        print(f"Preparing {self.dataset_name} {split} dataset for verl training...")

        # Load raw data
        raw_data = self._load_raw_data(split)
        print(f"Loaded {len(raw_data)} samples from {split} split")

        # Process data into verl format
        processed_data = self._process_data(raw_data, max_samples)
        print(f"Processed {len(processed_data)} samples")

        # Determine output path
        if output_path is None:
            output_dir = Path("data") / "aflow" / self.dataset_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{split}.parquet"

        # Save to parquet (verl's preferred format)
        self._save_data(processed_data, output_path)
        print(f"Saved prepared data to {output_path}")

        return str(output_path)

    def _load_raw_data(self, split: str) -> List[Dict[str, Any]]:
        """Load raw data from AFlow data directory."""
        # Try different file formats and locations
        possible_files = [
            self.data_dir / f"{split}.json",
            self.data_dir / f"{split}.jsonl",
            self.data_dir / "test.json" if split == "val" else None,  # Some datasets use test for validation
        ]

        for file_path in possible_files:
            if file_path and file_path.exists():
                return self._read_json_file(file_path)

        # If no file found, try to construct sample data
        print(f"Warning: No data file found for {self.dataset_name}/{split}")
        print(f"Checked: {[str(f) for f in possible_files if f]}")
        return self._create_sample_data()

    def _read_json_file(self, file_path: Path) -> List[Dict]:
        """Read JSON or JSONL file."""
        data = []

        with open(file_path, 'r', encoding='utf-8') as f:
            # Try JSON first
            try:
                data = json.load(f)
                if isinstance(data, dict):
                    # Some datasets wrap samples in a dict
                    data = data.get('examples', data.get('data', [data]))
                return data
            except json.JSONDecodeError:
                pass

            # Try JSONL
            f.seek(0)
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))

        return data

    def _process_data(self, raw_data: List[Dict], max_samples: Optional[int]) -> List[Dict]:
        """Process raw data into verl format."""
        processed = []

        for i, item in enumerate(raw_data):
            if max_samples and i >= max_samples:
                break

            # Extract problem and answer based on dataset format
            problem, answer = self._extract_problem_answer(item)

            if not problem:
                continue

            # Create verl-format sample
            sample = {
                'problem': problem,
                'ground_truth': answer,
                'dataset': self.dataset_name,
                'id': item.get('id', item.get('idx', i)),
                'metadata': self._extract_metadata(item),
            }

            processed.append(sample)

        return processed

    def _extract_problem_answer(self, item: Dict) -> tuple[str, str]:
        """Extract problem statement and answer from dataset item."""
        # Common field names for problems
        problem_fields = ['question', 'problem', 'prompt', 'input', 'query', 'text']
        answer_fields = ['answer', 'solution', 'output', 'target', 'ground_truth']

        problem = ""
        answer = ""

        # Find problem
        for field in problem_fields:
            if field in item:
                problem = str(item[field])
                break

        # Find answer
        for field in answer_fields:
            if field in item:
                answer = str(item[field])
                break

        # Dataset-specific extraction
        if self.dataset_name == "GSM8K":
            problem = item.get('question', '')
            answer = item.get('answer', '').split('####')[-1].strip() if '####' in item.get('answer', '') else item.get('answer', '')

        elif self.dataset_name == "MATH":
            problem = item.get('problem', '')
            answer = item.get('solution', '')

        elif self.dataset_name in ["HumanEval", "MBPP"]:
            problem = item.get('prompt', '') + '\n' + item.get('description', '')
            answer = item.get('canonical_solution', item.get('code', ''))

        elif self.dataset_name == "HotpotQA":
            problem = item.get('question', '')
            answer = item.get('answer', '')
            # Add context if available
            if 'context' in item:
                problem = f"Context: {item['context']}\n\nQuestion: {problem}"

        elif self.dataset_name == "DROP":
            problem = item.get('passage', '') + '\n\nQuestion: ' + item.get('question', '')
            answer = item.get('answer', '')

        return problem.strip(), answer.strip()

    def _extract_metadata(self, item: Dict) -> Dict[str, Any]:
        """Extract additional metadata from item."""
        metadata = {}

        # Common metadata fields
        meta_fields = ['difficulty', 'category', 'level', 'type', 'tags']

        for field in meta_fields:
            if field in item:
                metadata[field] = item[field]

        # Dataset-specific metadata
        if self.dataset_name == "MATH":
            metadata['subject'] = item.get('type', '')
            metadata['level'] = item.get('level', '')

        elif self.dataset_name in ["HumanEval", "MBPP"]:
            metadata['task_id'] = item.get('task_id', item.get('task', ''))
            metadata['test_cases'] = item.get('test', item.get('test_list', []))

        return metadata

    def _save_data(self, data: List[Dict], output_path: str):
        """Save processed data to parquet file."""
        df = pd.DataFrame(data)
        df.to_parquet(output_path, engine='pyarrow', index=False)

    def _create_sample_data(self) -> List[Dict]:
        """Create sample data for testing when real data is unavailable."""
        print("Creating sample data for testing...")

        samples = {
            "GSM8K": [
                {
                    'question': 'John has 5 apples. He buys 3 more. How many apples does he have?',
                    'answer': 'John starts with 5 apples and buys 3 more. 5 + 3 = 8. #### 8'
                },
                {
                    'question': 'A box contains 12 chocolates. Sarah eats 4. How many are left?',
                    'answer': 'Starting with 12 and removing 4: 12 - 4 = 8. #### 8'
                }
            ],
            "MATH": [
                {
                    'problem': 'Solve for x: 2x + 5 = 13',
                    'solution': '2x + 5 = 13\\n2x = 8\\nx = 4\\n\\boxed{4}'
                }
            ],
            "HumanEval": [
                {
                    'prompt': 'def add_numbers(a, b):\n    """Return the sum of two numbers."""',
                    'canonical_solution': '    return a + b'
                }
            ],
        }

        return samples.get(self.dataset_name, [
            {'question': 'Sample problem', 'answer': 'Sample answer'}
        ])


def main():
    """Main entry point for data preparation."""
    parser = argparse.ArgumentParser(description="Prepare AFlow data for verl training")

    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['GSM8K', 'MATH', 'HumanEval', 'MBPP', 'HotpotQA', 'DROP'],
        help='Dataset name'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        choices=['train', 'val', 'test'],
        help='Dataset split'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output path for prepared data'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum number of samples to process'
    )
    parser.add_argument(
        '--aflow-root',
        type=str,
        default='../../AFlow',
        help='Root directory of AFlow repository'
    )

    args = parser.parse_args()

    # Create preparator
    preparator = AFlowDataPreparator(args.dataset, args.aflow_root)

    # Prepare dataset
    output_path = preparator.prepare_dataset(
        split=args.split,
        output_path=args.output,
        max_samples=args.max_samples
    )

    print(f"\n✓ Data preparation complete!")
    print(f"  Dataset: {args.dataset}")
    print(f"  Split: {args.split}")
    print(f"  Output: {output_path}")


if __name__ == "__main__":
    main()
