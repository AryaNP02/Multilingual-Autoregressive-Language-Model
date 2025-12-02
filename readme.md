# Multilingual Autoregressive Language Model

A transformer-based causal language model trained from scratch on English, Hindi, and Bhojpuri languages, with fine-tuning capabilities for mathematical reasoning tasks.

## 🎯 Project Overview

This project implements a 138M-parameter Qwen3-based autoregressive language model trained on 3.2B tokens across three languages. The model demonstrates multilingual text generation capabilities and can be fine-tuned for specific reasoning tasks.

### Key Features

- **Multilingual Support**: Trained on English, Hindi, and Bhojpuri with custom tokenizer
- **From-Scratch Training**: Complete pipeline from data preprocessing to model deployment
- **Custom Tokenizer**: 48K vocabulary SentencePiece unigram tokenizer with 100% vocabulary coverage
- **Fine-tuning Ready**: LoRA-based adaptation for mathematical reasoning tasks
- **Comprehensive Evaluation**: Detailed perplexity and accuracy metrics across languages

## 📊 Model Statistics

| Metric | Value |
|--------|-------|
| **Parameters** | 137.85M |
| **Training Tokens** | 3.2B |
| **Vocabulary Size** | 48K |
| **Architecture** | Qwen3 (Dense) |
| **Hidden Size** | 512 |
| **Layers** | 18 |
| **Overall Perplexity** | 70.20 |

### Dataset Statistics

| Language | Size (GB) | Sentences (M) | Tokens (B) | Token % |
|----------|-----------|---------------|------------|---------|
| English | 6.61 | 55 | 1.58 | 48.32% |
| Hindi | 12.3 | 48 | 1.29 | 39.45% |
| Bhojpuri | 4.0 | 19 | 0.40 | 12.23% |
| **Total** | **22.91** | **122** | **3.27** | **100%** |

## 🏗️ Architecture

The model uses a modified Qwen3 architecture with the following configuration:

- **Model Type**: Qwen3ForCausalLM
- **Vocabulary Size**: 48,000
- **Hidden Size**: 512
- **FFN Dimension**: 2,048 (4 × 512)
- **Number of Layers**: 18
- **Tokenizer**: SentencePiece Unigram with 100% character coverage


## 🚀 Getting Started

### Prerequisites

```bash
pip install torch transformers sentencepiece wandb
pip install nltk indic-nlp-library kenlm
```

### Phase 1: Data Preprocessing

```bash
# Preprocess raw corpus
bash preprocessing.sh

# Split into train/val/test
python split.py
```

**Data Sources**:
- **English**: C4 dataset
- **Hindi**: IITB-IndicMonoDoc, Leipzig Corpora
- **Bhojpuri**: 14+ sources including NLLB, WikiMedia, VarDial, LoResMT datasets

### Phase 2: Tokenizer Training

```bash
# Train tokenizer on 20M sentences (5:4:1 ratio for en:hi:bho)
bash tokenizer/tokenizer.sh

# Analyze tokenizer statistics
bash tokenizer/tok_analyze.sh
```

### Phase 3: Model Pretraining

```bash
# Train model from scratch
bash pretraining.sh
```

Training configuration:
- 3.2B tokens across three languages
- 327M tokens for validation
- Logged with Weights & Biases

### Phase 4: Fine-tuning

Fine-tune the pretrained model on mathematical reasoning tasks:

```python
# Generate synthetic task data
python task_data.py

# Fine-tune using LoRA (see finetuning.ipynb)
# Tasks: Exponents (FT100) and Fraction-to-Decimal (FT97)
```

**Fine-tuning Details**:
- Method: LoRA (rank=8)
- Adapted layers: Query, Key, Value, Output projections
- Training data: 40K sentences (12K each for en/hi, 6K for bho)
- Split: 67% train, 16% validation, 17% test

### Phase 5: Evaluation

```bash
# Evaluate pretrained model
python evaluation/eval_pretrain.py

# Compare with 5-gram baseline
python evaluation/eval_pretrain_kenlm.py

# Evaluate fine-tuned model (see eval_finetuned.ipynb)
```

## 📈 Results

### Pretrained Model Performance

| Language | Loss | Perplexity | Accuracy |
|----------|------|------------|----------|
| English | 4.4072 | 82.04 | 0.0004 |
| Hindi | 4.0400 | 56.83 | 0.0014 |
| Bhojpuri | 4.1455 | 63.15 | 0.0030 |
| **Overall** | **4.2513** | **70.20** | **0.0011** |

### Fine-tuned Model Performance

| Task | Language | Decayed Accuracy | Accuracy | Loss |
|------|----------|------------------|----------|------|
| FT97 (Fraction→Decimal) | English | 0.9912 | 0.0794 | 0.6626 |
| FT97 (Fraction→Decimal) | Hindi | 0.9912 | 0.0626 | 0.6544 |
| FT97 (Fraction→Decimal) | Bhojpuri | 0.9918 | 0.0876 | 0.7123 |
| FT100 (Exponents) | English | 0.0056 | 0.0047 | 0.5629 |
| FT100 (Exponents) | Hindi | 0.0056 | 0.0056 | 0.5399 |
| FT100 (Exponents) | Bhojpuri | 0.0000 | 0.0000 | 0.5951 |

**Key Findings**:
- Fraction-to-decimal task achieved 99% decayed accuracy across languages
- Model shows stronger performance on Hindi and Bhojpuri relative to English despite token distribution
- Fine-tuning demonstrates task-specific adaptation capabilities with LoRA

### Tokenizer Statistics

| Language | Vocab Coverage | Tokens/Word | Chars/Token | Bytes/Token |
|----------|----------------|-------------|-------------|-------------|
| English | 100% | 1.3261 | 4.49 | 4.49 |
| Hindi | 100% | 1.2452 | 4.13 | 10.23 |
| Bhojpuri | 100% | 1.2382 | 4.06 | 10.75 |
| **Overall** | **100%** | **1.3075** | **4.41** | **7.52** |



## 📝 Technical Details

### Preprocessing Pipeline

1. HTML tag handling and Unicode normalization
2. Devanagari to Arabic numeral conversion (Hindi/Bhojpuri)
3. Noise cleaning and whitespace normalization
4. MD5-based line-level deduplication
5. Sentence segmentation (NLTK for English, IndicNLP for Hindi/Bhojpuri)
6. Train/val/test split (98:1:1)

### Fine-tuning Metrics

- **Decayed Accuracy**: `e^(-0.5 × |difference|)` measuring numerical closeness
- **Has Number**: Binary metric for valid numerical output
- **Standard Loss**: Cross-entropy loss for sequence generation

