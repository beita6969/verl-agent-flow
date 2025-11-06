"""
Dataset Mixer

Implements various strategies for mixing multiple datasets:
- Uniform mixing
- Weighted mixing
- Curriculum learning
- Progressive difficulty
- Task-balanced mixing
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum
import random
import pandas as pd
import numpy as np
from dataclasses import dataclass


class MixingStrategy(Enum):
    """Dataset mixing strategies."""
    UNIFORM = "uniform"  # Equal samples from each dataset
    WEIGHTED = "weighted"  # User-specified weights
    PROPORTIONAL = "proportional"  # Proportional to dataset size
    CURRICULUM = "curriculum"  # Easy to hard progression
    TASK_BALANCED = "task_balanced"  # Balance across task types


@dataclass
class DatasetSpec:
    """Specification for a dataset in the mixture."""
    name: str
    path: str
    weight: float = 1.0
    max_samples: Optional[int] = None
    repeats: int = 1
    difficulty: str = "medium"  # "easy", "medium", "hard"
    task_type: str = "general"  # "math", "qa", "code", etc.


class DatasetMixer:
    """
    Mixes multiple datasets according to specified strategy.
    """

    DIFFICULTY_ORDER = {
        'easy': 1,
        'medium': 2,
        'hard': 3,
        'very_hard': 4,
    }

    def __init__(self, output_dir: str = "data/mixed"):
        """
        Initialize mixer.

        Args:
            output_dir: Directory for mixed dataset output
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def mix(
        self,
        datasets: List[DatasetSpec],
        strategy: MixingStrategy = MixingStrategy.WEIGHTED,
        total_samples: Optional[int] = None,
        output_name: str = "mixed_dataset",
        shuffle: bool = True,
        val_split: float = 0.05,
        seed: int = 42
    ) -> Tuple[str, str]:
        """
        Mix datasets according to strategy.

        Args:
            datasets: List of dataset specifications
            strategy: Mixing strategy to use
            total_samples: Target total samples (None = use all)
            output_name: Name for output dataset
            shuffle: Whether to shuffle final mixture
            val_split: Fraction for validation split
            seed: Random seed

        Returns:
            Tuple of (train_path, val_path)
        """
        random.seed(seed)
        np.random.seed(seed)

        print(f"\n{'='*60}")
        print(f"Mixing Datasets: {strategy.value}")
        print(f"{'='*60}")

        # Load all datasets
        loaded_datasets = []
        for spec in datasets:
            df = self._load_dataset(spec)
            if df is not None:
                loaded_datasets.append((spec, df))
                print(f"  Loaded {spec.name}: {len(df)} samples")

        if not loaded_datasets:
            raise ValueError("No datasets loaded")

        # Apply mixing strategy
        if strategy == MixingStrategy.UNIFORM:
            mixed = self._mix_uniform(loaded_datasets, total_samples)
        elif strategy == MixingStrategy.WEIGHTED:
            mixed = self._mix_weighted(loaded_datasets, total_samples)
        elif strategy == MixingStrategy.PROPORTIONAL:
            mixed = self._mix_proportional(loaded_datasets, total_samples)
        elif strategy == MixingStrategy.CURRICULUM:
            mixed = self._mix_curriculum(loaded_datasets, total_samples)
        elif strategy == MixingStrategy.TASK_BALANCED:
            mixed = self._mix_task_balanced(loaded_datasets, total_samples)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Shuffle
        if shuffle:
            mixed = mixed.sample(frac=1, random_state=seed).reset_index(drop=True)

        print(f"\nTotal mixed samples: {len(mixed)}")

        # Split train/val
        if val_split > 0:
            val_size = int(len(mixed) * val_split)
            val_df = mixed[:val_size]
            train_df = mixed[val_size:]
        else:
            train_df = mixed
            val_df = pd.DataFrame()

        # Save
        train_path = self.output_dir / f"{output_name}_train.parquet"
        train_df.to_parquet(train_path, engine='pyarrow', index=False)
        print(f"Saved train: {len(train_df)} samples → {train_path}")

        val_path = None
        if len(val_df) > 0:
            val_path = self.output_dir / f"{output_name}_val.parquet"
            val_df.to_parquet(val_path, engine='pyarrow', index=False)
            print(f"Saved val: {len(val_df)} samples → {val_path}")

        return str(train_path), str(val_path) if val_path else None

    def _load_dataset(self, spec: DatasetSpec) -> Optional[pd.DataFrame]:
        """Load a single dataset."""
        path = Path(spec.path)

        # Try different file locations
        candidates = [
            path / "train.parquet",
            path / "data.parquet",
            Path(spec.path) if str(spec.path).endswith('.parquet') else None,
        ]

        df = None
        for candidate in candidates:
            if candidate and candidate.exists():
                df = pd.read_parquet(candidate)
                break

        if df is None:
            print(f"Warning: Could not find data for {spec.name} at {path}")
            return None

        # Apply max_samples
        if spec.max_samples and len(df) > spec.max_samples:
            df = df.sample(n=spec.max_samples, random_state=42)

        # Apply repeats
        if spec.repeats > 1:
            df = pd.concat([df] * spec.repeats, ignore_index=True)

        # Add metadata
        df['_source_dataset'] = spec.name
        df['_task_type'] = spec.task_type
        df['_difficulty'] = spec.difficulty

        return df

    def _mix_uniform(
        self,
        loaded_datasets: List[Tuple[DatasetSpec, pd.DataFrame]],
        total_samples: Optional[int]
    ) -> pd.DataFrame:
        """Mix datasets with equal samples from each."""
        n_datasets = len(loaded_datasets)

        if total_samples:
            samples_per_dataset = total_samples // n_datasets
        else:
            # Use minimum dataset size
            samples_per_dataset = min(len(df) for _, df in loaded_datasets)

        print(f"\nUniform mixing: {samples_per_dataset} samples per dataset")

        dfs = []
        for spec, df in loaded_datasets:
            if len(df) >= samples_per_dataset:
                sampled = df.sample(n=samples_per_dataset, random_state=42)
            else:
                sampled = df
            dfs.append(sampled)
            print(f"  {spec.name}: {len(sampled)} samples")

        return pd.concat(dfs, ignore_index=True)

    def _mix_weighted(
        self,
        loaded_datasets: List[Tuple[DatasetSpec, pd.DataFrame]],
        total_samples: Optional[int]
    ) -> pd.DataFrame:
        """Mix datasets according to specified weights."""
        # Normalize weights
        total_weight = sum(spec.weight for spec, _ in loaded_datasets)

        if not total_samples:
            # Use weighted average of dataset sizes
            total_samples = int(sum(
                len(df) * (spec.weight / total_weight)
                for spec, df in loaded_datasets
            ))

        print(f"\nWeighted mixing: {total_samples} total samples")

        dfs = []
        for spec, df in loaded_datasets:
            # Calculate samples for this dataset
            n_samples = int(total_samples * (spec.weight / total_weight))
            n_samples = min(n_samples, len(df))  # Can't exceed available

            sampled = df.sample(n=n_samples, random_state=42)
            dfs.append(sampled)

            percentage = (spec.weight / total_weight) * 100
            print(f"  {spec.name}: {len(sampled)} samples ({percentage:.1f}%)")

        return pd.concat(dfs, ignore_index=True)

    def _mix_proportional(
        self,
        loaded_datasets: List[Tuple[DatasetSpec, pd.DataFrame]],
        total_samples: Optional[int]
    ) -> pd.DataFrame:
        """Mix datasets proportional to their sizes."""
        total_available = sum(len(df) for _, df in loaded_datasets)

        if not total_samples:
            total_samples = total_available

        print(f"\nProportional mixing: {total_samples} total samples")

        dfs = []
        for spec, df in loaded_datasets:
            # Proportional to dataset size
            proportion = len(df) / total_available
            n_samples = int(total_samples * proportion)
            n_samples = min(n_samples, len(df))

            sampled = df.sample(n=n_samples, random_state=42)
            dfs.append(sampled)

            percentage = proportion * 100
            print(f"  {spec.name}: {len(sampled)} samples ({percentage:.1f}%)")

        return pd.concat(dfs, ignore_index=True)

    def _mix_curriculum(
        self,
        loaded_datasets: List[Tuple[DatasetSpec, pd.DataFrame]],
        total_samples: Optional[int]
    ) -> pd.DataFrame:
        """Mix datasets in curriculum order (easy to hard)."""
        # Sort by difficulty
        sorted_datasets = sorted(
            loaded_datasets,
            key=lambda x: self.DIFFICULTY_ORDER.get(x[0].difficulty, 2)
        )

        print(f"\nCurriculum mixing (easy → hard):")

        # In curriculum learning, we don't shuffle - we want ordered progression
        # But we still use all data from each level

        dfs = []
        for spec, df in sorted_datasets:
            dfs.append(df)
            difficulty = spec.difficulty
            print(f"  {difficulty:10s} | {spec.name:15s}: {len(df)} samples")

        mixed = pd.concat(dfs, ignore_index=True)

        # If total_samples specified, sample from end (harder problems)
        if total_samples and len(mixed) > total_samples:
            # Keep hard problems, sample from easier ones
            mixed = mixed.tail(total_samples)

        return mixed

    def _mix_task_balanced(
        self,
        loaded_datasets: List[Tuple[DatasetSpec, pd.DataFrame]],
        total_samples: Optional[int]
    ) -> pd.DataFrame:
        """Mix datasets balanced across task types."""
        # Group by task type
        by_task = {}
        for spec, df in loaded_datasets:
            task = spec.task_type
            if task not in by_task:
                by_task[task] = []
            by_task[task].append((spec, df))

        n_tasks = len(by_task)

        if not total_samples:
            total_samples = sum(len(df) for _, df in loaded_datasets)

        samples_per_task = total_samples // n_tasks

        print(f"\nTask-balanced mixing: {samples_per_task} samples per task type")

        dfs = []
        for task, task_datasets in sorted(by_task.items()):
            # Distribute evenly within task
            n_datasets_in_task = len(task_datasets)
            samples_per_dataset = samples_per_task // n_datasets_in_task

            print(f"\n  {task.upper()} ({n_datasets_in_task} datasets):")

            for spec, df in task_datasets:
                n_samples = min(samples_per_dataset, len(df))
                sampled = df.sample(n=n_samples, random_state=42)
                dfs.append(sampled)
                print(f"    {spec.name}: {len(sampled)} samples")

        return pd.concat(dfs, ignore_index=True)

    def create_curriculum_stages(
        self,
        datasets: List[DatasetSpec],
        n_stages: int = 3,
        output_prefix: str = "curriculum_stage"
    ) -> List[str]:
        """
        Create multiple dataset files for curriculum learning stages.

        Args:
            datasets: Datasets sorted by difficulty
            n_stages: Number of curriculum stages
            output_prefix: Prefix for output files

        Returns:
            List of paths to stage files
        """
        # Sort by difficulty
        sorted_datasets = sorted(
            datasets,
            key=lambda x: self.DIFFICULTY_ORDER.get(x.difficulty, 2)
        )

        # Split into stages
        datasets_per_stage = len(sorted_datasets) // n_stages
        stage_paths = []

        for stage in range(n_stages):
            start_idx = stage * datasets_per_stage
            end_idx = start_idx + datasets_per_stage if stage < n_stages - 1 else len(sorted_datasets)

            stage_datasets = sorted_datasets[start_idx:end_idx]

            print(f"\nStage {stage + 1}: {[d.name for d in stage_datasets]}")

            # Mix stage datasets
            train_path, val_path = self.mix(
                datasets=stage_datasets,
                strategy=MixingStrategy.WEIGHTED,
                output_name=f"{output_prefix}_{stage+1}",
                shuffle=True
            )

            stage_paths.append(train_path)

        return stage_paths


def create_recommended_mixture() -> List[DatasetSpec]:
    """
    Create recommended dataset mixture for general agent training.

    Based on analysis, this mixture provides:
    - 40% Math (GSM8K, MATH, DeepMath)
    - 30% QA/Search (NQ, HotpotQA)
    - 20% Code (HumanEval, MBPP)
    - 10% Alignment (HH-RLHF)
    """
    return [
        # Math (40%)
        DatasetSpec(
            name="gsm8k",
            path="data/downloaded/gsm8k",
            weight=0.15,
            repeats=4,
            difficulty="easy",
            task_type="math"
        ),
        DatasetSpec(
            name="math",
            path="data/downloaded/math",
            weight=0.15,
            repeats=4,
            difficulty="hard",
            task_type="math"
        ),
        DatasetSpec(
            name="deepmath",
            path="data/downloaded/deepmath",
            weight=0.10,
            max_samples=50000,
            difficulty="medium",
            task_type="math"
        ),

        # QA/Search (30%)
        DatasetSpec(
            name="nq",
            path="data/downloaded/nq",
            weight=0.15,
            max_samples=40000,
            difficulty="easy",
            task_type="qa"
        ),
        DatasetSpec(
            name="hotpotqa",
            path="data/downloaded/hotpotqa",
            weight=0.15,
            max_samples=30000,
            difficulty="medium",
            task_type="qa"
        ),

        # Code (20%)
        DatasetSpec(
            name="humaneval",
            path="data/downloaded/humaneval",
            weight=0.10,
            repeats=30,
            difficulty="medium",
            task_type="code"
        ),
        DatasetSpec(
            name="mbpp",
            path="data/downloaded/mbpp",
            weight=0.10,
            repeats=10,
            difficulty="easy",
            task_type="code"
        ),

        # Alignment (10%)
        DatasetSpec(
            name="hh_rlhf",
            path="data/downloaded/hh_rlhf",
            weight=0.10,
            max_samples=20000,
            difficulty="easy",
            task_type="alignment"
        ),
    ]


def main():
    """CLI for dataset mixer."""
    import argparse

    parser = argparse.ArgumentParser(description="Mix datasets for training")
    parser.add_argument(
        '--strategy',
        type=str,
        choices=['uniform', 'weighted', 'proportional', 'curriculum', 'task_balanced'],
        default='weighted',
        help='Mixing strategy'
    )
    parser.add_argument(
        '--recommended',
        action='store_true',
        help='Use recommended mixture'
    )
    parser.add_argument(
        '--total-samples',
        type=int,
        help='Target total samples'
    )
    parser.add_argument(
        '--output-name',
        default='mixed_dataset',
        help='Output dataset name'
    )
    parser.add_argument(
        '--output-dir',
        default='data/mixed',
        help='Output directory'
    )

    args = parser.parse_args()

    mixer = DatasetMixer(output_dir=args.output_dir)

    if args.recommended:
        print("Using recommended mixture...")
        datasets = create_recommended_mixture()
    else:
        print("Error: Please specify --recommended or provide dataset list")
        return

    # Mix datasets
    strategy = MixingStrategy(args.strategy)
    train_path, val_path = mixer.mix(
        datasets=datasets,
        strategy=strategy,
        total_samples=args.total_samples,
        output_name=args.output_name
    )

    print(f"\n{'='*60}")
    print(f"Mixed dataset created!")
    print(f"  Train: {train_path}")
    if val_path:
        print(f"  Val: {val_path}")


if __name__ == "__main__":
    main()
