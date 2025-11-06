"""
Dataset Downloader

Downloads and prepares datasets from multiple sources:
- verl-agent preprocessing scripts
- AFlow benchmark datasets
- AgentFlow training data
- Direct HuggingFace downloads
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from datasets import load_dataset
import pandas as pd

# Add repository paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../verl-agent'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AgentFlow'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../AFlow'))


class DatasetDownloader:
    """
    Unified dataset downloader for all supported datasets.

    Supports:
    - verl-agent datasets (GSM8K, MATH, HH-RLHF, etc.)
    - AgentFlow datasets (NQ, DeepMath)
    - AFlow benchmark datasets
    - Direct HuggingFace datasets
    """

    DATASET_CONFIGS = {
        # Math datasets
        'gsm8k': {
            'source': 'verl',
            'script': 'examples/data_preprocess/gsm8k.py',
            'hf_path': 'openai/gsm8k',
            'size': 7500,
            'task': 'math',
        },
        'gsm8k_tool': {
            'source': 'verl',
            'script': 'examples/data_preprocess/gsm8k_multiturn_w_tool.py',
            'size': 7500,
            'task': 'math',
        },
        'math': {
            'source': 'verl',
            'script': 'examples/data_preprocess/math_dataset.py',
            'hf_path': 'DigitalLearningGmbH/MATH-lighteval',
            'size': 7500,
            'task': 'math',
        },
        'deepmath': {
            'source': 'agentflow',
            'hf_path': 'zwhe99/DeepMath-103K',
            'size': 103000,
            'task': 'math',
        },
        'aime2024': {
            'source': 'verl',
            'script': 'examples/data_preprocess/aime2024_multiturn_w_tool.py',
            'hf_path': 'Maxwell-Jia/AIME_2024',
            'size': 30,
            'task': 'math',
        },

        # QA / Search datasets
        'nq': {
            'source': 'agentflow',
            'hf_path': 'RUC-NLPIR/FlashRAG_datasets',
            'subset': 'nq',
            'size': 79000,
            'task': 'qa',
        },
        'hotpotqa': {
            'source': 'aflow',
            'hf_path': 'hotpot_qa',
            'subset': 'fullwiki',
            'size': 90000,
            'task': 'qa',
        },
        'search_r1': {
            'source': 'verl',
            'script': 'examples/data_preprocess/preprocess_search_r1_dataset.py',
            'hf_path': 'PeterJinGo/nq_hotpotqa_train',
            'size': 50000,
            'task': 'qa',
        },

        # Code datasets
        'humaneval': {
            'source': 'hf',
            'hf_path': 'openai/openai_humaneval',
            'size': 164,
            'task': 'code',
        },
        'mbpp': {
            'source': 'hf',
            'hf_path': 'google-research-datasets/mbpp',
            'size': 500,
            'task': 'code',
        },

        # Alignment datasets
        'hh_rlhf': {
            'source': 'verl',
            'script': 'examples/data_preprocess/full_hh_rlhf.py',
            'hf_path': 'Dahoas/full-hh-rlhf',
            'size': 160000,
            'task': 'alignment',
        },

        # Commonsense
        'hellaswag': {
            'source': 'verl',
            'script': 'examples/data_preprocess/hellaswag.py',
            'hf_path': 'Rowan/hellaswag',
            'size': 40000,
            'task': 'commonsense',
        },
    }

    def __init__(self, output_dir: str = "data/downloaded"):
        """
        Initialize downloader.

        Args:
            output_dir: Base directory for downloaded datasets
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Find repository roots
        self.verl_root = self._find_repo_root('verl-agent')
        self.aflow_root = self._find_repo_root('AFlow')
        self.agentflow_root = self._find_repo_root('AgentFlow')

    def _find_repo_root(self, repo_name: str) -> Optional[Path]:
        """Find repository root directory."""
        current = Path(__file__).parent
        for _ in range(5):  # Search up to 5 levels
            candidate = current / repo_name
            if candidate.exists() and candidate.is_dir():
                return candidate
            current = current.parent
        return None

    def download(
        self,
        dataset_names: List[str],
        force_redownload: bool = False
    ) -> Dict[str, str]:
        """
        Download specified datasets.

        Args:
            dataset_names: List of dataset names to download
            force_redownload: Whether to re-download existing datasets

        Returns:
            Dictionary mapping dataset name to output path
        """
        results = {}

        for name in dataset_names:
            print(f"\n{'='*60}")
            print(f"Downloading: {name}")
            print(f"{'='*60}")

            if name not in self.DATASET_CONFIGS:
                print(f"Warning: Unknown dataset '{name}', skipping")
                continue

            config = self.DATASET_CONFIGS[name]
            dataset_dir = self.output_dir / name

            # Check if already exists
            if dataset_dir.exists() and not force_redownload:
                train_file = dataset_dir / "train.parquet"
                if train_file.exists():
                    print(f"Dataset already exists at {dataset_dir}")
                    results[name] = str(dataset_dir)
                    continue

            # Download based on source
            source = config['source']

            try:
                if source == 'verl':
                    output_path = self._download_verl_dataset(name, config)
                elif source == 'agentflow':
                    output_path = self._download_agentflow_dataset(name, config)
                elif source == 'aflow':
                    output_path = self._download_aflow_dataset(name, config)
                elif source == 'hf':
                    output_path = self._download_hf_dataset(name, config)
                else:
                    print(f"Unknown source: {source}")
                    continue

                results[name] = output_path
                print(f"✓ Successfully downloaded to {output_path}")

            except Exception as e:
                print(f"✗ Failed to download {name}: {e}")
                continue

        return results

    def _download_verl_dataset(self, name: str, config: Dict) -> str:
        """Download dataset using verl-agent preprocessing script."""
        if not self.verl_root:
            raise RuntimeError("verl-agent repository not found")

        script_path = self.verl_root / config['script']
        if not script_path.exists():
            raise FileNotFoundError(f"Script not found: {script_path}")

        output_path = self.output_dir / name

        # Run preprocessing script
        cmd = [
            sys.executable,
            str(script_path),
            '--local_dir', str(output_path)
        ]

        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(
            cmd,
            cwd=str(self.verl_root),
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(f"Script output:\n{result.stdout}")
            print(f"Script errors:\n{result.stderr}")
            raise RuntimeError(f"Preprocessing script failed")

        return str(output_path)

    def _download_agentflow_dataset(self, name: str, config: Dict) -> str:
        """Download dataset in AgentFlow format."""
        output_path = self.output_dir / name
        output_path.mkdir(parents=True, exist_ok=True)

        # Load from HuggingFace
        hf_path = config['hf_path']
        subset = config.get('subset')

        print(f"Loading from HuggingFace: {hf_path}")

        if subset:
            dataset = load_dataset(hf_path, subset, split='train')
        else:
            dataset = load_dataset(hf_path, split='train')

        # Convert to parquet
        df = dataset.to_pandas()

        # Save
        train_file = output_path / "train.parquet"
        df.to_parquet(train_file, engine='pyarrow', index=False)

        print(f"Saved {len(df)} samples to {train_file}")

        return str(output_path)

    def _download_aflow_dataset(self, name: str, config: Dict) -> str:
        """Download AFlow benchmark dataset."""
        if not self.aflow_root:
            raise RuntimeError("AFlow repository not found")

        output_path = self.output_dir / name
        output_path.mkdir(parents=True, exist_ok=True)

        # Try to use AFlow's download script
        download_script = self.aflow_root / "data" / "download_data.py"

        if download_script.exists():
            # Use AFlow's downloader
            cmd = [sys.executable, str(download_script)]
            subprocess.run(cmd, cwd=str(self.aflow_root))

            # Copy to our output directory
            aflow_data_dir = self.aflow_root / "data" / "datasets" / name.upper()
            if aflow_data_dir.exists():
                import shutil
                shutil.copytree(aflow_data_dir, output_path, dirs_exist_ok=True)
        else:
            # Fallback: download from HuggingFace
            self._download_hf_dataset(name, config)

        return str(output_path)

    def _download_hf_dataset(self, name: str, config: Dict) -> str:
        """Download dataset directly from HuggingFace."""
        output_path = self.output_dir / name
        output_path.mkdir(parents=True, exist_ok=True)

        hf_path = config['hf_path']
        print(f"Loading from HuggingFace: {hf_path}")

        # Load dataset
        dataset = load_dataset(hf_path)

        # Save train split
        if 'train' in dataset:
            train_df = dataset['train'].to_pandas()
            train_file = output_path / "train.parquet"
            train_df.to_parquet(train_file, engine='pyarrow', index=False)
            print(f"Saved train: {len(train_df)} samples")

        # Save test split if available
        if 'test' in dataset:
            test_df = dataset['test'].to_pandas()
            test_file = output_path / "test.parquet"
            test_df.to_parquet(test_file, engine='pyarrow', index=False)
            print(f"Saved test: {len(test_df)} samples")

        return str(output_path)

    def list_available_datasets(self) -> List[str]:
        """List all available dataset names."""
        return list(self.DATASET_CONFIGS.keys())

    def get_dataset_info(self, name: str) -> Optional[Dict]:
        """Get information about a specific dataset."""
        return self.DATASET_CONFIGS.get(name)

    def print_catalog(self):
        """Print formatted dataset catalog."""
        print("\n" + "="*80)
        print("AVAILABLE DATASETS")
        print("="*80)

        # Group by task
        by_task = {}
        for name, config in self.DATASET_CONFIGS.items():
            task = config.get('task', 'other')
            if task not in by_task:
                by_task[task] = []
            by_task[task].append((name, config))

        for task, datasets in sorted(by_task.items()):
            print(f"\n{task.upper()} ({len(datasets)} datasets):")
            print("-" * 80)

            for name, config in sorted(datasets):
                size = config.get('size', 'Unknown')
                source = config.get('source', 'unknown')
                print(f"  {name:20s} | Size: {size:>10s} | Source: {source}")


def main():
    """CLI for dataset downloader."""
    import argparse

    parser = argparse.ArgumentParser(description="Download datasets for training")
    parser.add_argument(
        '--datasets',
        nargs='+',
        help='Dataset names to download (or "all" for everything)'
    )
    parser.add_argument(
        '--output-dir',
        default='data/downloaded',
        help='Output directory'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-download'
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available datasets'
    )

    args = parser.parse_args()

    downloader = DatasetDownloader(output_dir=args.output_dir)

    if args.list:
        downloader.print_catalog()
        return

    if not args.datasets:
        print("Error: Specify datasets to download or use --list to see available datasets")
        return

    # Handle "all"
    if 'all' in args.datasets:
        datasets = downloader.list_available_datasets()
    else:
        datasets = args.datasets

    # Download
    results = downloader.download(datasets, force_redownload=args.force)

    print(f"\n{'='*80}")
    print(f"Downloaded {len(results)} datasets")
    print(f"{'='*80}")
    for name, path in results.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
