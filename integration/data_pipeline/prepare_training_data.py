"""
Complete Data Preparation Pipeline

End-to-end script for preparing training data:
1. Download datasets
2. Convert formats if needed
3. Mix according to strategy
4. Create train/val splits
5. Generate statistics
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

from dataset_downloader import DatasetDownloader
from dataset_mixer import DatasetMixer, DatasetSpec, MixingStrategy, create_recommended_mixture
from format_converter_v2 import FormatConverterV2, DatasetFormat
from data_validator import DataValidator
from token_filter import TokenFilter


class DataPipeline:
    """Complete data preparation pipeline."""

    def __init__(
        self,
        base_dir: str = "data",
        enable_validation: bool = True,
        strict: bool = True,
        enable_token_filter: bool = True,
        tokenizer_name: str = "Qwen/Qwen2.5-7B-Instruct",
        max_token_length: int = 4096
    ):
        """
        Initialize pipeline.

        Args:
            base_dir: Base directory for all data
            enable_validation: Enable data validation (recommended)
            strict: Strict validation mode (recommended)
            enable_token_filter: Enable token length filtering (recommended)
            tokenizer_name: Tokenizer for token counting
            max_token_length: Maximum token length (default 4096)
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.downloaded_dir = self.base_dir / "downloaded"
        self.converted_dir = self.base_dir / "converted"
        self.mixed_dir = self.base_dir / "mixed"

        self.downloader = DatasetDownloader(output_dir=str(self.downloaded_dir))
        self.mixer = DatasetMixer(output_dir=str(self.mixed_dir))
        self.converter = FormatConverterV2()
        self.validator = DataValidator(strict=strict) if enable_validation else None
        self.enable_validation = enable_validation

        # Token filter
        self.token_filter = None
        self.enable_token_filter = enable_token_filter
        if enable_token_filter:
            try:
                self.token_filter = TokenFilter(
                    tokenizer_name=tokenizer_name,
                    max_length=max_token_length,
                    show_progress=True
                )
            except Exception as e:
                print(f"⚠️  Failed to load tokenizer: {e}")
                print("Token filtering will be disabled")
                self.enable_token_filter = False

    def prepare_recommended(
        self,
        download: bool = True,
        mix_strategy: str = "weighted",
        output_name: str = "recommended_mixture"
    ) -> Dict[str, str]:
        """
        Prepare recommended dataset mixture.

        Args:
            download: Whether to download datasets
            mix_strategy: Mixing strategy to use
            output_name: Name for output dataset

        Returns:
            Dictionary with paths to train/val files
        """
        print(f"\n{'='*80}")
        print("RECOMMENDED DATASET PREPARATION")
        print(f"{'='*80}\n")

        # Get recommended mixture
        dataset_specs = create_recommended_mixture()

        # Extract dataset names
        dataset_names = [spec.name for spec in dataset_specs]

        # Download if requested
        if download:
            print("\nStep 1: Downloading datasets...")
            downloaded = self.downloader.download(dataset_names)
            print(f"Downloaded {len(downloaded)} datasets")
        else:
            print("\nStep 1: Skipping download (using existing data)")

        # Mix datasets
        print("\nStep 2: Mixing datasets...")
        strategy = MixingStrategy(mix_strategy)

        train_path, val_path = self.mixer.mix(
            datasets=dataset_specs,
            strategy=strategy,
            output_name=output_name,
            shuffle=True,
            val_split=0.05
        )

        # Validate mixed data
        if self.enable_validation:
            print("\nStep 3: Validating mixed data...")
            train_df = pd.read_parquet(train_path)
            filtered_train_df, val_result = self.validator.filter_invalid_samples(train_df, 'verl')

            if len(filtered_train_df) < len(train_df):
                print(f"⚠️  Filtered {len(train_df) - len(filtered_train_df)} invalid samples from training data")
                filtered_train_df.to_parquet(train_path, index=False)
            else:
                print("✅ All training samples passed validation")

            if val_path:
                val_df = pd.read_parquet(val_path)
                filtered_val_df, _ = self.validator.filter_invalid_samples(val_df, 'verl')

                if len(filtered_val_df) < len(val_df):
                    print(f"⚠️  Filtered {len(val_df) - len(filtered_val_df)} invalid samples from validation data")
                    filtered_val_df.to_parquet(val_path, index=False)
                else:
                    print("✅ All validation samples passed validation")

        # Filter by token length
        if self.enable_token_filter and self.token_filter:
            print("\nStep 4: Filtering by token length...")
            train_df = pd.read_parquet(train_path)
            filtered_train_df, token_stats = self.token_filter.filter_dataframe(train_df, 'verl')

            if len(filtered_train_df) < len(train_df):
                print(f"⚠️  Filtered {len(train_df) - len(filtered_train_df)} samples exceeding token limit")
                filtered_train_df.to_parquet(train_path, index=False)
            else:
                print("✅ All samples within token limit")

            if val_path:
                val_df = pd.read_parquet(val_path)
                filtered_val_df, _ = self.token_filter.filter_dataframe(val_df, 'verl')

                if len(filtered_val_df) < len(val_df):
                    print(f"⚠️  Filtered {len(val_df) - len(filtered_val_df)} validation samples exceeding token limit")
                    filtered_val_df.to_parquet(val_path, index=False)

        # Generate statistics
        print("\nStep 5: Generating statistics...")
        stats = self._generate_statistics(train_path, val_path)
        stats_path = Path(train_path).parent / f"{output_name}_stats.json"

        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"Statistics saved to {stats_path}")

        # Print summary
        self._print_summary(stats)

        return {
            'train': train_path,
            'val': val_path,
            'stats': str(stats_path)
        }

    def prepare_custom(
        self,
        datasets: List[Dict[str, Any]],
        download: bool = True,
        mix_strategy: str = "weighted",
        output_name: str = "custom_mixture"
    ) -> Dict[str, str]:
        """
        Prepare custom dataset mixture.

        Args:
            datasets: List of dataset configurations
            download: Whether to download datasets
            mix_strategy: Mixing strategy
            output_name: Output name

        Returns:
            Dictionary with paths
        """
        print(f"\n{'='*80}")
        print("CUSTOM DATASET PREPARATION")
        print(f"{'='*80}\n")

        # Convert to DatasetSpec objects
        dataset_specs = []
        dataset_names = []

        for ds in datasets:
            spec = DatasetSpec(
                name=ds['name'],
                path=ds.get('path', f"data/downloaded/{ds['name']}"),
                weight=ds.get('weight', 1.0),
                max_samples=ds.get('max_samples'),
                repeats=ds.get('repeats', 1),
                difficulty=ds.get('difficulty', 'medium'),
                task_type=ds.get('task_type', 'general')
            )
            dataset_specs.append(spec)
            dataset_names.append(ds['name'])

        # Download if requested
        if download:
            print("\nStep 1: Downloading datasets...")
            downloaded = self.downloader.download(dataset_names)
            print(f"Downloaded {len(downloaded)} datasets")
        else:
            print("\nStep 1: Skipping download")

        # Mix
        print("\nStep 2: Mixing datasets...")
        strategy = MixingStrategy(mix_strategy)

        train_path, val_path = self.mixer.mix(
            datasets=dataset_specs,
            strategy=strategy,
            output_name=output_name,
            shuffle=True,
            val_split=0.05
        )

        # Validate
        if self.enable_validation:
            print("\nStep 3: Validating mixed data...")
            train_df = pd.read_parquet(train_path)
            filtered_train_df, _ = self.validator.filter_invalid_samples(train_df, 'verl')

            if len(filtered_train_df) < len(train_df):
                print(f"⚠️  Filtered {len(train_df) - len(filtered_train_df)} invalid samples")
                filtered_train_df.to_parquet(train_path, index=False)
            else:
                print("✅ All samples passed validation")

        # Filter by token length
        if self.enable_token_filter and self.token_filter:
            print("\nStep 4: Filtering by token length...")
            train_df = pd.read_parquet(train_path)
            filtered_train_df, _ = self.token_filter.filter_dataframe(train_df, 'verl')

            if len(filtered_train_df) < len(train_df):
                print(f"⚠️  Filtered {len(train_df) - len(filtered_train_df)} samples exceeding token limit")
                filtered_train_df.to_parquet(train_path, index=False)
            else:
                print("✅ All samples within token limit")

        # Statistics
        print("\nStep 5: Generating statistics...")
        stats = self._generate_statistics(train_path, val_path)
        stats_path = Path(train_path).parent / f"{output_name}_stats.json"

        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        self._print_summary(stats)

        return {
            'train': train_path,
            'val': val_path,
            'stats': str(stats_path)
        }

    def prepare_curriculum(
        self,
        datasets: List[Dict[str, Any]],
        n_stages: int = 3,
        download: bool = True,
        output_prefix: str = "curriculum_stage"
    ) -> List[str]:
        """
        Prepare curriculum learning stages.

        Args:
            datasets: Datasets sorted by difficulty
            n_stages: Number of stages
            download: Whether to download
            output_prefix: Prefix for output files

        Returns:
            List of paths to stage files
        """
        print(f"\n{'='*80}")
        print("CURRICULUM LEARNING PREPARATION")
        print(f"{'='*80}\n")

        # Convert to specs
        dataset_specs = []
        dataset_names = []

        for ds in datasets:
            spec = DatasetSpec(
                name=ds['name'],
                path=ds.get('path', f"data/downloaded/{ds['name']}"),
                weight=ds.get('weight', 1.0),
                max_samples=ds.get('max_samples'),
                repeats=ds.get('repeats', 1),
                difficulty=ds.get('difficulty', 'medium'),
                task_type=ds.get('task_type', 'general')
            )
            dataset_specs.append(spec)
            dataset_names.append(ds['name'])

        # Download
        if download:
            print("\nStep 1: Downloading datasets...")
            self.downloader.download(dataset_names)

        # Create stages
        print(f"\nStep 2: Creating {n_stages} curriculum stages...")
        stage_paths = self.mixer.create_curriculum_stages(
            datasets=dataset_specs,
            n_stages=n_stages,
            output_prefix=output_prefix
        )

        print(f"\n{'='*80}")
        print(f"Created {len(stage_paths)} curriculum stages")
        for i, path in enumerate(stage_paths):
            print(f"  Stage {i+1}: {path}")

        return stage_paths

    def _generate_statistics(self, train_path: str, val_path: str = None) -> Dict[str, Any]:
        """Generate dataset statistics."""
        stats = {}

        # Train stats
        train_df = pd.read_parquet(train_path)

        stats['train'] = {
            'total_samples': len(train_df),
            'by_source': train_df['_source_dataset'].value_counts().to_dict() if '_source_dataset' in train_df.columns else {},
            'by_task': train_df['_task_type'].value_counts().to_dict() if '_task_type' in train_df.columns else {},
            'by_difficulty': train_df['_difficulty'].value_counts().to_dict() if '_difficulty' in train_df.columns else {},
        }

        # Val stats
        if val_path:
            val_df = pd.read_parquet(val_path)
            stats['val'] = {
                'total_samples': len(val_df),
                'by_source': val_df['_source_dataset'].value_counts().to_dict() if '_source_dataset' in val_df.columns else {},
            }

        return stats

    def _print_summary(self, stats: Dict[str, Any]):
        """Print statistics summary."""
        print(f"\n{'='*80}")
        print("DATASET STATISTICS")
        print(f"{'='*80}")

        # Train
        print(f"\nTrain: {stats['train']['total_samples']} samples")

        if stats['train'].get('by_source'):
            print("\n  By Source:")
            for source, count in sorted(stats['train']['by_source'].items()):
                pct = (count / stats['train']['total_samples']) * 100
                print(f"    {source:15s}: {count:6d} ({pct:5.1f}%)")

        if stats['train'].get('by_task'):
            print("\n  By Task Type:")
            for task, count in sorted(stats['train']['by_task'].items()):
                pct = (count / stats['train']['total_samples']) * 100
                print(f"    {task:15s}: {count:6d} ({pct:5.1f}%)")

        # Val
        if 'val' in stats:
            print(f"\nValidation: {stats['val']['total_samples']} samples")


def main():
    """CLI for data preparation pipeline."""
    parser = argparse.ArgumentParser(description="Prepare training data")

    parser.add_argument(
        '--mode',
        type=str,
        choices=['recommended', 'custom', 'curriculum'],
        default='recommended',
        help='Preparation mode'
    )
    parser.add_argument(
        '--no-download',
        action='store_true',
        help='Skip downloading (use existing data)'
    )
    parser.add_argument(
        '--strategy',
        type=str,
        default='weighted',
        choices=['uniform', 'weighted', 'proportional', 'task_balanced'],
        help='Mixing strategy'
    )
    parser.add_argument(
        '--output-name',
        type=str,
        default=None,
        help='Output dataset name'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='JSON config file for custom datasets'
    )
    parser.add_argument(
        '--base-dir',
        type=str,
        default='data',
        help='Base data directory'
    )
    parser.add_argument(
        '--no-validation',
        action='store_true',
        help='Disable data validation (not recommended)'
    )
    parser.add_argument(
        '--no-strict',
        action='store_true',
        help='Non-strict validation mode (warnings not treated as errors)'
    )
    parser.add_argument(
        '--no-token-filter',
        action='store_true',
        help='Disable token length filtering (not recommended)'
    )
    parser.add_argument(
        '--tokenizer',
        type=str,
        default='Qwen/Qwen2.5-7B-Instruct',
        help='Tokenizer to use for token counting'
    )
    parser.add_argument(
        '--max-tokens',
        type=int,
        default=4096,
        help='Maximum token length (default 4096)'
    )

    args = parser.parse_args()

    pipeline = DataPipeline(
        base_dir=args.base_dir,
        enable_validation=not args.no_validation,
        strict=not args.no_strict,
        enable_token_filter=not args.no_token_filter,
        tokenizer_name=args.tokenizer,
        max_token_length=args.max_tokens
    )

    if args.mode == 'recommended':
        output_name = args.output_name or 'recommended_mixture'
        result = pipeline.prepare_recommended(
            download=not args.no_download,
            mix_strategy=args.strategy,
            output_name=output_name
        )

        print(f"\n{'='*80}")
        print("PREPARATION COMPLETE!")
        print(f"{'='*80}")
        print(f"\nTrain: {result['train']}")
        print(f"Val: {result['val']}")
        print(f"Stats: {result['stats']}")

    elif args.mode == 'custom':
        if not args.config:
            print("Error: --config required for custom mode")
            return

        with open(args.config, 'r') as f:
            config = json.load(f)

        datasets = config.get('datasets', [])
        output_name = args.output_name or config.get('output_name', 'custom_mixture')

        result = pipeline.prepare_custom(
            datasets=datasets,
            download=not args.no_download,
            mix_strategy=args.strategy,
            output_name=output_name
        )

        print(f"\n{'='*80}")
        print("PREPARATION COMPLETE!")
        print(f"{'='*80}")
        print(f"\nTrain: {result['train']}")
        print(f"Val: {result['val']}")
        print(f"Stats: {result['stats']}")

    elif args.mode == 'curriculum':
        if not args.config:
            print("Error: --config required for curriculum mode")
            return

        with open(args.config, 'r') as f:
            config = json.load(f)

        datasets = config.get('datasets', [])
        n_stages = config.get('n_stages', 3)
        output_prefix = args.output_name or config.get('output_prefix', 'curriculum_stage')

        stage_paths = pipeline.prepare_curriculum(
            datasets=datasets,
            n_stages=n_stages,
            download=not args.no_download,
            output_prefix=output_prefix
        )

        print(f"\n{'='*80}")
        print("CURRICULUM PREPARATION COMPLETE!")
        print(f"{'='*80}")
        for i, path in enumerate(stage_paths):
            print(f"Stage {i+1}: {path}")


if __name__ == "__main__":
    main()
