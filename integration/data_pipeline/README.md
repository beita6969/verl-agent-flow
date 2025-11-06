# Data Pipeline for Hybrid Dataset Preparation

Automated pipeline for downloading, mixing, and preparing training datasets from multiple sources.

---

## Quick Start

### 1. Prepare Recommended Mixture (One Command)

```bash
python prepare_training_data.py --mode recommended
```

**What it does**:
- Downloads 8 datasets (GSM8K, MATH, DeepMath, NQ, HotpotQA, HumanEval, MBPP, HH-RLHF)
- Mixes with recommended weights (40% math, 30% QA, 20% code, 10% alignment)
- Creates train/val split (95%/5%)
- Generates statistics

**Output**:
```
data/mixed/
├── recommended_mixture_train.parquet  (~200K samples)
├── recommended_mixture_val.parquet    (~10K samples)
└── recommended_mixture_stats.json
```

**Time**: ~2-3 hours (mostly downloading)
**Storage**: ~50GB

---

## Components

### 1. DatasetDownloader

Downloads datasets from HuggingFace, verl-agent, AFlow, and AgentFlow.

**Usage**:
```bash
# List available datasets
python dataset_downloader.py --list

# Download specific datasets
python dataset_downloader.py --datasets gsm8k math nq

# Download all
python dataset_downloader.py --datasets all
```

**Supported datasets**: 14 datasets (see catalog below)

---

### 2. DatasetMixer

Mixes datasets according to various strategies.

**Usage**:
```bash
# Use recommended mixture
python dataset_mixer.py --recommended --strategy weighted

# Custom total samples
python dataset_mixer.py --recommended --total-samples 100000
```

**Strategies**:
- `uniform`: Equal samples from each
- `weighted`: User-specified weights (recommended)
- `proportional`: Proportional to dataset sizes
- `curriculum`: Easy-to-hard progression
- `task_balanced`: Balance across task types

---

### 3. FormatConverter

Converts between different data formats.

**Usage**:
```bash
python format_converter.py \
    --input data.json \
    --output data.parquet \
    --source-format standard \
    --target-format verl \
    --task-type math
```

**Supported formats**:
- `verl`: verl-agent training format
- `aflow`: AFlow benchmark format
- `agentflow`: AgentFlow training format
- `standard`: Generic JSON format

---

### 4. CompletePipeline

End-to-end preparation.

**Usage**:
```bash
# Recommended
python prepare_training_data.py --mode recommended

# Custom (with config file)
python prepare_training_data.py --mode custom --config my_config.json

# Curriculum learning
python prepare_training_data.py --mode curriculum --config curriculum.json
```

---

## Dataset Catalog

| Dataset | Task | Size | Difficulty |
|---------|------|------|------------|
| gsm8k | Math | 7.5K | Easy |
| math | Math | 7.5K | Hard |
| deepmath | Math | 103K | Medium |
| aime2024 | Math | 30 | Very Hard |
| nq | QA | 79K | Easy |
| hotpotqa | QA | 90K | Medium |
| search_r1 | QA | 50K | Medium |
| humaneval | Code | 164 | Medium |
| mbpp | Code | 500 | Easy |
| hh_rlhf | Alignment | 160K | Easy |
| hellaswag | Commonsense | 40K | Medium |

**Total**: ~550K samples

---

## Configuration Files

### Recommended Mixture

See `configs/recommended_mixture.json`:
- 40% Math (GSM8K, MATH, DeepMath)
- 30% QA (NQ, HotpotQA)
- 20% Code (HumanEval, MBPP)
- 10% Alignment (HH-RLHF)

### Curriculum Learning

See `configs/curriculum_learning.json`:
- Stage 1: Easy (GSM8K)
- Stage 2: Medium (DeepMath, MATH)
- Stage 3: Hard (AIME)

---

## Advanced Usage

### Custom Mixture Config

Create `my_mixture.json`:
```json
{
  "name": "Custom Mixture",
  "output_name": "my_mixture",
  "datasets": [
    {
      "name": "gsm8k",
      "weight": 0.5,
      "repeats": 4,
      "difficulty": "easy",
      "task_type": "math"
    },
    {
      "name": "math",
      "weight": 0.5,
      "repeats": 4,
      "difficulty": "hard",
      "task_type": "math"
    }
  ]
}
```

Run:
```bash
python prepare_training_data.py --mode custom --config my_mixture.json
```

---

### Programmatic Usage

```python
from data_pipeline import DatasetDownloader, DatasetMixer, DatasetSpec

# Download
downloader = DatasetDownloader(output_dir="data/downloaded")
downloader.download(['gsm8k', 'math'])

# Mix
mixer = DatasetMixer(output_dir="data/mixed")
datasets = [
    DatasetSpec(name="gsm8k", path="data/downloaded/gsm8k", weight=0.5),
    DatasetSpec(name="math", path="data/downloaded/math", weight=0.5)
]

train_path, val_path = mixer.mix(
    datasets=datasets,
    strategy=MixingStrategy.WEIGHTED,
    output_name="my_mixture"
)
```

---

## File Structure

```
data/
├── downloaded/           # Raw downloaded datasets
│   ├── gsm8k/
│   │   ├── train.parquet
│   │   └── test.parquet
│   ├── math/
│   └── ...
│
└── mixed/               # Mixed datasets ready for training
    ├── recommended_mixture_train.parquet
    ├── recommended_mixture_val.parquet
    └── recommended_mixture_stats.json
```

---

## Examples

### Example 1: Quick Math Dataset

```bash
# Download only math datasets
python dataset_downloader.py --datasets gsm8k math deepmath

# Create math-only mixture
python dataset_mixer.py \
    --recommended \
    --strategy weighted \
    --output-name math_only
```

### Example 2: Curriculum Learning

```bash
# Prepare curriculum stages
python prepare_training_data.py \
    --mode curriculum \
    --config configs/curriculum_learning.json

# Train sequentially
bash train_stage_1.sh
bash train_stage_2.sh
bash train_stage_3.sh
```

### Example 3: Add Your Own Dataset

```python
# Convert your dataset to standard format
{
  "question": "Your question",
  "answer": "Expected answer"
}

# Convert to verl format
python format_converter.py \
    --input my_dataset.json \
    --output my_dataset_verl.parquet \
    --source-format standard \
    --target-format verl

# Add to mixture config
{
  "datasets": [
    ...,
    {
      "name": "my_dataset",
      "path": "data/converted/my_dataset_verl.parquet",
      "weight": 0.1,
      "task_type": "custom"
    }
  ]
}
```

---

## Troubleshooting

**Issue**: HuggingFace download fails

**Solution**:
```bash
pip install --upgrade huggingface_hub
huggingface-cli login
```

---

**Issue**: Out of memory

**Solution**: Reduce sample counts
```bash
python prepare_training_data.py \
    --mode recommended \
    --total-samples 50000
```

---

**Issue**: Dataset not found

**Solution**: Check available datasets
```bash
python dataset_downloader.py --list
```

---

## Performance

**Download time** (with good network):
- Small dataset (HumanEval, AIME): ~1 min
- Medium dataset (GSM8K, MATH): ~5-10 min
- Large dataset (DeepMath, NQ): ~20-30 min
- **All datasets**: ~2-3 hours

**Mixing time**:
- 200K samples: ~5 min
- 1M samples: ~15 min

**Storage**:
- Downloaded datasets: ~50GB
- Mixed datasets: ~10GB
- **Total**: ~60GB

---

## Dependencies

```bash
pip install pandas pyarrow datasets transformers huggingface_hub
```

---

## Complete Documentation

See `../../DATASET_DESIGN_DOCUMENT.md` for:
- Complete dataset analysis
- Detailed mixing strategies
- Training recommendations
- Implementation guide

---

## Quick Reference

```bash
# List datasets
python dataset_downloader.py --list

# Download recommended
python dataset_downloader.py \
    --datasets gsm8k math deepmath nq hotpotqa humaneval mbpp hh_rlhf

# Prepare recommended mixture
python prepare_training_data.py --mode recommended

# Check output
python -c "
import pandas as pd
df = pd.read_parquet('data/mixed/recommended_mixture_train.parquet')
print(f'Samples: {len(df)}')
print(df['_task_type'].value_counts())
"
```

---

**Created**: 2025-11-05
**Status**: Production Ready
**Version**: 1.0
