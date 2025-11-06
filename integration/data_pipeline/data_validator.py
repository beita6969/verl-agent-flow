"""
Data Validator - CRITICAL FIX for Issue 4.1

Validates data quality and format correctness to prevent garbage data
from causing training failures.

Validates:
- verl-agent format requirements
- AgentFlow format requirements
- Sample quality (non-empty, valid UTF-8, reasonable length)
- Ground truth availability
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import json


def convert_numpy_types(obj):
    """Convert numpy types to Python native types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    return obj


class ValidationResult:
    """Results of data validation."""

    def __init__(self):
        self.valid_samples = 0
        self.invalid_samples = 0
        self.errors: List[Dict[str, Any]] = []
        self.warnings: List[Dict[str, Any]] = []

    def add_error(self, idx: int, field: str, message: str):
        """Add validation error."""
        self.invalid_samples += 1
        self.errors.append({
            'index': idx,
            'field': field,
            'message': message
        })

    def add_warning(self, idx: int, field: str, message: str):
        """Add validation warning."""
        self.warnings.append({
            'index': idx,
            'field': field,
            'message': message
        })

    def mark_valid(self):
        """Mark sample as valid."""
        self.valid_samples += 1

    def is_valid(self) -> bool:
        """Check if validation passed."""
        return self.invalid_samples == 0

    def summary(self) -> str:
        """Get validation summary."""
        total = self.valid_samples + self.invalid_samples
        return f"""
Validation Results:
  Total samples: {total}
  Valid: {self.valid_samples} ({100*self.valid_samples/total:.1f}%)
  Invalid: {self.invalid_samples} ({100*self.invalid_samples/total:.1f}%)
  Errors: {len(self.errors)}
  Warnings: {len(self.warnings)}
"""


class DataValidator:
    """
    Validates data quality and format correctness.

    Prevents garbage data from entering training pipeline.
    """

    def __init__(self, strict: bool = True):
        """
        Initialize validator.

        Args:
            strict: If True, treat warnings as errors
        """
        self.strict = strict

    def validate_verl_format(self, sample: Dict, idx: int) -> Tuple[bool, List[str]]:
        """
        Validate verl-agent format requirements.

        Based on verl-agent/examples/data_preprocess/gsm8k.py

        Required structure:
        {
            'data_source': str,
            'prompt': [{'role': 'user', 'content': str}],
            'ability': str,
            'reward_model': {'style': str, 'ground_truth': str},
            'extra_info': {'split': str, 'index': int, 'answer': str, 'question': str}
        }
        """
        errors = []

        # Check required top-level fields
        required_fields = ['data_source', 'prompt', 'ability', 'reward_model', 'extra_info']
        for field in required_fields:
            if field not in sample:
                errors.append(f"Missing required field: {field}")

        if errors:
            return False, errors

        # Validate prompt structure
        prompt = sample.get('prompt', [])
        if not isinstance(prompt, list):
            errors.append(f"'prompt' must be a list, got {type(prompt)}")
        elif len(prompt) == 0:
            errors.append("'prompt' is empty")
        else:
            # Check only user role (Issue 1.1 fix verification)
            for i, msg in enumerate(prompt):
                if not isinstance(msg, dict):
                    errors.append(f"prompt[{i}] must be dict, got {type(msg)}")
                    continue

                if 'role' not in msg:
                    errors.append(f"prompt[{i}] missing 'role' field")
                if 'content' not in msg:
                    errors.append(f"prompt[{i}] missing 'content' field")

                # Verify no system role (Issue 1.1)
                if msg.get('role') == 'system':
                    errors.append(f"prompt[{i}] contains 'system' role (verl-agent only uses 'user' role)")

                # Check content is non-empty
                content = msg.get('content', '')
                if not content or not content.strip():
                    errors.append(f"prompt[{i}] has empty content")

        # Validate reward_model
        reward_model = sample.get('reward_model', {})
        if not isinstance(reward_model, dict):
            errors.append(f"'reward_model' must be dict, got {type(reward_model)}")
        else:
            if 'style' not in reward_model:
                errors.append("'reward_model' missing 'style' field")
            if 'ground_truth' not in reward_model:
                errors.append("'reward_model' missing 'ground_truth' field")
            else:
                gt = reward_model['ground_truth']
                if not gt or (isinstance(gt, str) and not gt.strip()):
                    errors.append("'ground_truth' is empty")

        # Validate extra_info (Issue 1.2 fix verification)
        extra_info = sample.get('extra_info', {})
        if not isinstance(extra_info, dict):
            errors.append(f"'extra_info' must be dict, got {type(extra_info)}")
        else:
            required_extra = ['split', 'index', 'answer', 'question']
            for field in required_extra:
                if field not in extra_info:
                    errors.append(f"'extra_info' missing required field: {field}")

        return len(errors) == 0, errors

    def validate_agentflow_format(self, sample: Dict, idx: int) -> Tuple[bool, List[str]]:
        """
        Validate AgentFlow format requirements.

        Based on AgentFlow test data schema (Issue 5.2 fix verification).

        Required structure:
        {
            'idx': int,
            'question': str,
            'answer': [str],
            'gen_text_store': str,
            'pid': str,
            'query': str,
            'image': None or str
        }
        """
        errors = []

        # Check required fields
        required_fields = ['idx', 'question', 'answer', 'gen_text_store', 'pid', 'query', 'image']
        for field in required_fields:
            if field not in sample:
                errors.append(f"Missing required field: {field}")

        if errors:
            return False, errors

        # Validate field types
        if 'idx' in sample and not isinstance(sample['idx'], int):
            errors.append(f"'idx' must be int, got {type(sample['idx'])}")

        if 'question' in sample:
            if not isinstance(sample['question'], str):
                errors.append(f"'question' must be str, got {type(sample['question'])}")
            elif not sample['question'].strip():
                errors.append("'question' is empty")

        if 'answer' in sample:
            if not isinstance(sample['answer'], list):
                errors.append(f"'answer' must be list, got {type(sample['answer'])} (Issue 5.2)")
            elif len(sample['answer']) == 0:
                errors.append("'answer' list is empty")
            elif not isinstance(sample['answer'][0], str):
                errors.append(f"'answer[0]' must be str, got {type(sample['answer'][0])}")

        if 'pid' in sample and not isinstance(sample['pid'], str):
            errors.append(f"'pid' must be str, got {type(sample['pid'])}")

        if 'query' in sample:
            if not isinstance(sample['query'], str):
                errors.append(f"'query' must be str, got {type(sample['query'])}")
            elif not sample['query'].strip():
                errors.append("'query' is empty")

        return len(errors) == 0, errors

    def validate_sample_quality(self, sample: Dict, idx: int) -> Tuple[bool, List[str]]:
        """
        Check general sample quality.

        Validates:
        - Non-empty content
        - Valid UTF-8
        - Reasonable length (< 100K chars)
        - No null bytes
        """
        errors = []
        warnings = []

        # Convert to JSON to check all fields
        try:
            json_str = json.dumps(sample)
        except (TypeError, ValueError) as e:
            errors.append(f"Cannot serialize to JSON: {e}")
            return False, errors

        # Check for null bytes
        if '\x00' in json_str:
            errors.append("Contains null bytes")

        # Check UTF-8 validity
        try:
            json_str.encode('utf-8')
        except UnicodeEncodeError as e:
            errors.append(f"Invalid UTF-8 encoding: {e}")

        # Check reasonable length
        if len(json_str) > 100000:  # 100K chars
            warnings.append(f"Very long sample ({len(json_str)} chars)")

        # Check for common issues
        str_repr = str(sample)
        if 'null' in str_repr.lower() and 'None' not in str_repr:
            warnings.append("Contains 'null' - may indicate missing data")

        return len(errors) == 0, errors + (warnings if self.strict else [])

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        format_type: str = 'verl'
    ) -> ValidationResult:
        """
        Validate entire dataframe.

        Args:
            df: DataFrame to validate
            format_type: 'verl' or 'agentflow'

        Returns:
            ValidationResult with detailed error information
        """
        result = ValidationResult()

        print(f"Validating {len(df)} samples ({format_type} format)...")

        for idx, row in df.iterrows():
            sample = row.to_dict()
            # Convert numpy types
            sample = convert_numpy_types(sample)
            sample_errors = []

            # Format-specific validation
            if format_type == 'verl':
                valid, errors = self.validate_verl_format(sample, idx)
                if not valid:
                    sample_errors.extend([f"[verl format] {e}" for e in errors])
            elif format_type == 'agentflow':
                valid, errors = self.validate_agentflow_format(sample, idx)
                if not valid:
                    sample_errors.extend([f"[agentflow format] {e}" for e in errors])
            else:
                result.add_error(idx, 'format', f"Unknown format type: {format_type}")
                continue

            # Quality validation
            valid, errors = self.validate_sample_quality(sample, idx)
            if not valid:
                sample_errors.extend([f"[quality] {e}" for e in errors])

            # Record results
            if sample_errors:
                for error in sample_errors:
                    result.add_error(idx, 'multiple', error)
            else:
                result.mark_valid()

            # Progress reporting
            if (idx + 1) % 1000 == 0:
                print(f"  Validated {idx + 1}/{len(df)} samples...")

        print(result.summary())

        return result

    def validate_file(
        self,
        file_path: str,
        format_type: str = 'verl'
    ) -> ValidationResult:
        """
        Validate data file.

        Args:
            file_path: Path to parquet file
            format_type: 'verl' or 'agentflow'

        Returns:
            ValidationResult
        """
        path = Path(file_path)

        if not path.exists():
            result = ValidationResult()
            result.add_error(0, 'file', f"File not found: {file_path}")
            return result

        if path.suffix != '.parquet':
            result = ValidationResult()
            result.add_error(0, 'file', f"Only parquet files supported, got {path.suffix}")
            return result

        print(f"Loading {file_path}...")
        df = pd.read_parquet(file_path)
        print(f"Loaded {len(df)} samples")

        return self.validate_dataframe(df, format_type)

    def filter_invalid_samples(
        self,
        df: pd.DataFrame,
        format_type: str = 'verl'
    ) -> Tuple[pd.DataFrame, ValidationResult]:
        """
        Filter out invalid samples from dataframe.

        Args:
            df: Input dataframe
            format_type: 'verl' or 'agentflow'

        Returns:
            (filtered_df, validation_result)
        """
        result = self.validate_dataframe(df, format_type)

        if result.is_valid():
            print("All samples valid, no filtering needed")
            return df, result

        # Get invalid indices
        invalid_indices = {err['index'] for err in result.errors}

        print(f"Filtering out {len(invalid_indices)} invalid samples...")
        filtered_df = df.drop(invalid_indices).reset_index(drop=True)

        print(f"Filtered dataset: {len(filtered_df)} samples (removed {len(df) - len(filtered_df)})")

        return filtered_df, result


def main():
    """CLI for data validator."""
    import argparse

    parser = argparse.ArgumentParser(description="Validate dataset format and quality")
    parser.add_argument('--input', required=True, help='Input parquet file')
    parser.add_argument(
        '--format',
        choices=['verl', 'agentflow'],
        default='verl',
        help='Data format to validate'
    )
    parser.add_argument(
        '--strict',
        action='store_true',
        help='Treat warnings as errors'
    )
    parser.add_argument(
        '--filter',
        action='store_true',
        help='Filter invalid samples and save'
    )
    parser.add_argument(
        '--output',
        help='Output path for filtered data (if --filter)'
    )

    args = parser.parse_args()

    validator = DataValidator(strict=args.strict)

    if args.filter:
        if not args.output:
            parser.error("--output required when using --filter")

        df = pd.read_parquet(args.input)
        filtered_df, result = validator.filter_invalid_samples(df, args.format)

        if len(filtered_df) < len(df):
            print(f"\nSaving filtered data to {args.output}...")
            filtered_df.to_parquet(args.output, index=False)
            print("Done")
        else:
            print("\nNo filtering needed")
    else:
        result = validator.validate_file(args.input, args.format)

        if not result.is_valid():
            print("\n❌ VALIDATION FAILED")
            print(f"\nFirst 10 errors:")
            for err in result.errors[:10]:
                print(f"  [{err['index']}] {err['field']}: {err['message']}")

            if len(result.errors) > 10:
                print(f"  ... and {len(result.errors) - 10} more errors")

            exit(1)
        else:
            print("\n✅ VALIDATION PASSED")
            exit(0)


if __name__ == "__main__":
    main()
