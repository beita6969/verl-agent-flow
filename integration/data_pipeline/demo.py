"""
Demo Script: Data Pipeline Usage Examples

Demonstrates different use cases of the data pipeline.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from dataset_downloader import DatasetDownloader
from dataset_mixer import DatasetMixer, DatasetSpec, MixingStrategy, create_recommended_mixture
from format_converter import FormatConverter, DatasetFormat


def demo_1_download_datasets():
    """Demo 1: Download datasets."""
    print("\n" + "="*80)
    print("DEMO 1: Download Datasets")
    print("="*80)

    downloader = DatasetDownloader(output_dir="data/demo/downloaded")

    # List available
    print("\nAvailable datasets:")
    downloader.print_catalog()

    # Download a few datasets
    print("\nDownloading GSM8K and MATH...")
    results = downloader.download(['gsm8k', 'math'])

    print(f"\nDownloaded {len(results)} datasets:")
    for name, path in results.items():
        print(f"  {name}: {path}")


def demo_2_simple_mixture():
    """Demo 2: Create simple mixture."""
    print("\n" + "="*80)
    print("DEMO 2: Simple Mixture")
    print("="*80)

    mixer = DatasetMixer(output_dir="data/demo/mixed")

    # Define datasets
    datasets = [
        DatasetSpec(
            name="gsm8k",
            path="data/demo/downloaded/gsm8k",
            weight=0.5,
            task_type="math"
        ),
        DatasetSpec(
            name="math",
            path="data/demo/downloaded/math",
            weight=0.5,
            task_type="math"
        ),
    ]

    # Mix with weighted strategy
    train_path, val_path = mixer.mix(
        datasets=datasets,
        strategy=MixingStrategy.WEIGHTED,
        total_samples=10000,
        output_name="demo_mixture",
        shuffle=True,
        val_split=0.1
    )

    print(f"\nMixed dataset created:")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")


def demo_3_recommended_mixture():
    """Demo 3: Use recommended mixture."""
    print("\n" + "="*80)
    print("DEMO 3: Recommended Mixture")
    print("="*80)

    mixer = DatasetMixer(output_dir="data/demo/mixed")

    # Get recommended specs
    datasets = create_recommended_mixture()

    print("\nRecommended mixture includes:")
    for spec in datasets:
        print(f"  {spec.name:15s} | Weight: {spec.weight:.2f} | Task: {spec.task_type}")

    # Mix (with smaller sample size for demo)
    print("\nCreating mixture...")
    train_path, val_path = mixer.mix(
        datasets=datasets,
        strategy=MixingStrategy.WEIGHTED,
        total_samples=50000,  # Smaller for demo
        output_name="demo_recommended",
        shuffle=True
    )

    print(f"\nRecommended mixture created:")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")


def demo_4_curriculum_learning():
    """Demo 4: Curriculum learning."""
    print("\n" + "="*80)
    print("DEMO 4: Curriculum Learning")
    print("="*80)

    mixer = DatasetMixer(output_dir="data/demo/mixed")

    # Define datasets by difficulty
    datasets = [
        # Easy
        DatasetSpec(
            name="gsm8k",
            path="data/demo/downloaded/gsm8k",
            weight=1.0,
            difficulty="easy",
            task_type="math"
        ),
        # Medium
        DatasetSpec(
            name="deepmath",
            path="data/demo/downloaded/deepmath",
            weight=1.0,
            difficulty="medium",
            task_type="math",
            max_samples=10000
        ),
        # Hard
        DatasetSpec(
            name="math",
            path="data/demo/downloaded/math",
            weight=1.0,
            difficulty="hard",
            task_type="math"
        ),
    ]

    print("\nCreating 3 curriculum stages...")
    stage_paths = mixer.create_curriculum_stages(
        datasets=datasets,
        n_stages=3,
        output_prefix="demo_curriculum_stage"
    )

    print(f"\nCurriculum stages created:")
    for i, path in enumerate(stage_paths):
        print(f"  Stage {i+1}: {path}")


def demo_5_format_conversion():
    """Demo 5: Format conversion."""
    print("\n" + "="*80)
    print("DEMO 5: Format Conversion")
    print("="*80)

    converter = FormatConverter()

    # Example: Create a simple dataset
    import pandas as pd

    sample_data = [
        {"question": "What is 2+2?", "answer": "4"},
        {"question": "What is the capital of France?", "answer": "Paris"},
    ]

    # Save as standard format
    input_path = "data/demo/sample_standard.parquet"
    Path(input_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sample_data).to_parquet(input_path)

    # Convert to verl format
    output_path = "data/demo/sample_verl.parquet"
    print(f"\nConverting standard → verl format...")
    converter.convert(
        input_path=input_path,
        output_path=output_path,
        source_format=DatasetFormat.STANDARD,
        target_format=DatasetFormat.VERL,
        task_type="qa"
    )

    print(f"Converted: {input_path} → {output_path}")

    # Show result
    df = pd.read_parquet(output_path)
    print(f"\nResult has {len(df)} samples")
    print(f"Columns: {list(df.columns)}")


def demo_6_statistics():
    """Demo 6: Dataset statistics."""
    print("\n" + "="*80)
    print("DEMO 6: Dataset Statistics")
    print("="*80)

    import pandas as pd

    # Load a mixed dataset
    train_path = "data/demo/mixed/demo_mixture_train.parquet"

    if Path(train_path).exists():
        df = pd.read_parquet(train_path)

        print(f"\nDataset: {train_path}")
        print(f"Total samples: {len(df)}")

        if '_source_dataset' in df.columns:
            print("\nBy Source:")
            print(df['_source_dataset'].value_counts())

        if '_task_type' in df.columns:
            print("\nBy Task Type:")
            print(df['_task_type'].value_counts())

        if '_difficulty' in df.columns:
            print("\nBy Difficulty:")
            print(df['_difficulty'].value_counts())
    else:
        print(f"\nNo mixed dataset found at {train_path}")
        print("Run demo_2 or demo_3 first to create a dataset")


def main():
    """Run demo based on command line argument."""
    import argparse

    parser = argparse.ArgumentParser(description="Data Pipeline Demo")
    parser.add_argument(
        '--demo',
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help='Demo number to run (1-6)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Run all demos'
    )

    args = parser.parse_args()

    demos = {
        1: ("Download Datasets", demo_1_download_datasets),
        2: ("Simple Mixture", demo_2_simple_mixture),
        3: ("Recommended Mixture", demo_3_recommended_mixture),
        4: ("Curriculum Learning", demo_4_curriculum_learning),
        5: ("Format Conversion", demo_5_format_conversion),
        6: ("Statistics", demo_6_statistics),
    }

    if args.all:
        print("\n" + "="*80)
        print("RUNNING ALL DEMOS")
        print("="*80)

        for num, (name, func) in demos.items():
            try:
                func()
            except Exception as e:
                print(f"\nDemo {num} failed: {e}")
                print("(This is expected if data doesn't exist yet)")
    elif args.demo:
        name, func = demos[args.demo]
        func()
    else:
        print("\nAvailable demos:")
        for num, (name, _) in demos.items():
            print(f"  {num}. {name}")
        print("\nUsage:")
        print("  python demo.py --demo 1    # Run demo 1")
        print("  python demo.py --all       # Run all demos")


if __name__ == "__main__":
    main()
