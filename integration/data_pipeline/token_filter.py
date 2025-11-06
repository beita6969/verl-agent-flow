"""
Token Filter - CRITICAL FIX for Issue 4.3

Filters samples by token length to prevent OOM during training.

Features:
- Token counting using specified tokenizer
- Length-based filtering
- Statistics generation
- Support for both verl and AgentFlow formats
"""

import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import json
from transformers import AutoTokenizer
from tqdm import tqdm


class TokenStatistics:
    """Token statistics for a dataset."""

    def __init__(self):
        self.total_samples = 0
        self.filtered_samples = 0
        self.token_counts: List[int] = []
        self.too_long_samples: List[Tuple[int, int]] = []  # (index, length)

    def add_sample(self, idx: int, token_count: int, filtered: bool = False):
        """Add sample statistics."""
        self.total_samples += 1
        self.token_counts.append(token_count)

        if filtered:
            self.filtered_samples += 1
            self.too_long_samples.append((idx, token_count))

    def summary(self) -> Dict[str, Any]:
        """Get statistics summary."""
        if not self.token_counts:
            return {'error': 'No samples'}

        import numpy as np

        return {
            'total_samples': self.total_samples,
            'kept_samples': self.total_samples - self.filtered_samples,
            'filtered_samples': self.filtered_samples,
            'filter_rate': self.filtered_samples / self.total_samples if self.total_samples > 0 else 0,
            'token_stats': {
                'min': int(np.min(self.token_counts)),
                'max': int(np.max(self.token_counts)),
                'mean': float(np.mean(self.token_counts)),
                'median': float(np.median(self.token_counts)),
                'p95': float(np.percentile(self.token_counts, 95)),
                'p99': float(np.percentile(self.token_counts, 99)),
            }
        }

    def print_summary(self):
        """Print statistics summary."""
        summary = self.summary()

        print(f"\nToken Statistics:")
        print(f"  Total samples: {summary['total_samples']}")
        print(f"  Kept samples: {summary['kept_samples']}")
        print(f"  Filtered samples: {summary['filtered_samples']} ({summary['filter_rate']*100:.1f}%)")

        stats = summary['token_stats']
        print(f"\n  Token counts:")
        print(f"    Min: {stats['min']}")
        print(f"    Mean: {stats['mean']:.0f}")
        print(f"    Median: {stats['median']:.0f}")
        print(f"    P95: {stats['p95']:.0f}")
        print(f"    P99: {stats['p99']:.0f}")
        print(f"    Max: {stats['max']}")


class TokenFilter:
    """
    Filter samples by token length.

    Prevents OOM during training by removing samples that exceed max_length.
    """

    def __init__(
        self,
        tokenizer_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_length: int = 4096,
        show_progress: bool = True
    ):
        """
        Initialize token filter.

        Args:
            tokenizer_name: HuggingFace tokenizer to use
            max_length: Maximum token length (default 4096 for most models)
            show_progress: Show progress bar
        """
        print(f"Loading tokenizer: {tokenizer_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.show_progress = show_progress
        print(f"Tokenizer loaded. Max length: {max_length}")

    def count_tokens_verl(self, sample: Dict) -> int:
        """
        Count tokens for verl format sample.

        Args:
            sample: verl format sample with 'prompt' field

        Returns:
            Total token count
        """
        prompt = sample.get('prompt', [])

        # Concatenate all messages
        text = ""
        for msg in prompt:
            content = msg.get('content', '')
            text += content + " "

        # Tokenize
        tokens = self.tokenizer.encode(text, add_special_tokens=True)
        return len(tokens)

    def count_tokens_agentflow(self, sample: Dict) -> int:
        """
        Count tokens for AgentFlow format sample.

        Args:
            sample: AgentFlow format with 'question' field

        Returns:
            Total token count
        """
        question = sample.get('question', '')
        tokens = self.tokenizer.encode(question, add_special_tokens=True)
        return len(tokens)

    def filter_dataframe(
        self,
        df: pd.DataFrame,
        format_type: str = 'verl'
    ) -> Tuple[pd.DataFrame, TokenStatistics]:
        """
        Filter dataframe by token length.

        Args:
            df: Input dataframe
            format_type: 'verl' or 'agentflow'

        Returns:
            (filtered_df, statistics)
        """
        stats = TokenStatistics()
        keep_indices = []

        count_func = self.count_tokens_verl if format_type == 'verl' else self.count_tokens_agentflow

        print(f"\nAnalyzing token lengths for {len(df)} samples...")

        iterator = tqdm(df.iterrows(), total=len(df), disable=not self.show_progress)

        for idx, row in iterator:
            sample = row.to_dict()

            try:
                token_count = count_func(sample)
            except Exception as e:
                print(f"\n⚠️  Error counting tokens for sample {idx}: {e}")
                token_count = 0

            # Check if within limit
            if token_count <= self.max_length:
                stats.add_sample(idx, token_count, filtered=False)
                keep_indices.append(idx)
            else:
                stats.add_sample(idx, token_count, filtered=True)

        # Filter dataframe
        filtered_df = df.loc[keep_indices].reset_index(drop=True)

        stats.print_summary()

        return filtered_df, stats

    def filter_file(
        self,
        input_path: str,
        output_path: str,
        format_type: str = 'verl',
        save_stats: bool = True
    ) -> TokenStatistics:
        """
        Filter parquet file by token length.

        Args:
            input_path: Input parquet file
            output_path: Output parquet file
            format_type: 'verl' or 'agentflow'
            save_stats: Save statistics to JSON

        Returns:
            TokenStatistics
        """
        print(f"Loading {input_path}...")
        df = pd.read_parquet(input_path)
        print(f"Loaded {len(df)} samples")

        # Filter
        filtered_df, stats = self.filter_dataframe(df, format_type)

        # Save filtered data
        if len(filtered_df) < len(df):
            print(f"\nSaving filtered data to {output_path}...")
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            filtered_df.to_parquet(output_path, index=False)
            print(f"Saved {len(filtered_df)} samples")
        else:
            print(f"\nNo samples filtered, copying to {output_path}...")
            filtered_df.to_parquet(output_path, index=False)

        # Save statistics
        if save_stats:
            stats_path = Path(output_path).with_suffix('.token_stats.json')
            print(f"Saving statistics to {stats_path}...")
            with open(stats_path, 'w') as f:
                json.dump(stats.summary(), f, indent=2)

        return stats

    def analyze_only(
        self,
        df: pd.DataFrame,
        format_type: str = 'verl'
    ) -> TokenStatistics:
        """
        Analyze token lengths without filtering.

        Args:
            df: Input dataframe
            format_type: 'verl' or 'agentflow'

        Returns:
            TokenStatistics
        """
        stats = TokenStatistics()
        count_func = self.count_tokens_verl if format_type == 'verl' else self.count_tokens_agentflow

        print(f"\nAnalyzing token lengths for {len(df)} samples...")

        iterator = tqdm(df.iterrows(), total=len(df), disable=not self.show_progress)

        for idx, row in iterator:
            sample = row.to_dict()

            try:
                token_count = count_func(sample)
                filtered = token_count > self.max_length
                stats.add_sample(idx, token_count, filtered=filtered)
            except Exception as e:
                print(f"\n⚠️  Error counting tokens for sample {idx}: {e}")

        stats.print_summary()

        return stats


def main():
    """CLI for token filter."""
    import argparse

    parser = argparse.ArgumentParser(description="Filter dataset by token length")
    parser.add_argument('--input', required=True, help='Input parquet file')
    parser.add_argument('--output', help='Output parquet file (filtered)')
    parser.add_argument(
        '--format',
        choices=['verl', 'agentflow'],
        default='verl',
        help='Data format'
    )
    parser.add_argument(
        '--tokenizer',
        default='Qwen/Qwen2.5-7B-Instruct',
        help='Tokenizer to use'
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=4096,
        help='Maximum token length'
    )
    parser.add_argument(
        '--analyze-only',
        action='store_true',
        help='Only analyze, do not filter'
    )
    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='Hide progress bar'
    )

    args = parser.parse_args()

    # Initialize filter
    token_filter = TokenFilter(
        tokenizer_name=args.tokenizer,
        max_length=args.max_length,
        show_progress=not args.no_progress
    )

    if args.analyze_only:
        # Analyze only
        df = pd.read_parquet(args.input)
        stats = token_filter.analyze_only(df, args.format)

        # Print detailed stats
        print(f"\n{'='*80}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*80}")

        if stats.too_long_samples:
            print(f"\nSamples exceeding {args.max_length} tokens:")
            for idx, length in stats.too_long_samples[:10]:
                print(f"  Sample {idx}: {length} tokens")
            if len(stats.too_long_samples) > 10:
                print(f"  ... and {len(stats.too_long_samples) - 10} more")
    else:
        # Filter
        if not args.output:
            parser.error("--output required when not using --analyze-only")

        stats = token_filter.filter_file(
            input_path=args.input,
            output_path=args.output,
            format_type=args.format
        )

        print(f"\n{'='*80}")
        print("FILTERING COMPLETE")
        print(f"{'='*80}")
        print(f"\nOutput: {args.output}")

        if stats.filtered_samples > 0:
            print(f"\n⚠️  Filtered {stats.filtered_samples} samples exceeding {args.max_length} tokens")
        else:
            print(f"\n✅ All samples within {args.max_length} token limit")


if __name__ == "__main__":
    main()
