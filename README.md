# News Language Model Trainer 📰

Fine-tune DistilGPT2 on AG News dataset to generate news-style text.

## The Problem

**Goal**: Build a model that can generate realistic news article text given a prompt.

**Challenge**: Training a language model from scratch requires massive data (hundreds of GBs) and compute (thousands of GPU hours). For example, GPT-2 was trained on 40GB of text using 256 TPUs.

**Solution**: **Transfer Learning** — Start with a pre-trained model (DistilGPT2) that already understands language, then fine-tune it on our specific domain (news articles). This requires only a fraction of the data and compute.

```
┌─────────────────┐      Fine-tune       ┌─────────────────┐
│   DistilGPT2    │  ───────────────────►│  News-GPT2      │
│ (General text)  │   AG News Dataset    │ (News-style)    │
└─────────────────┘                      └─────────────────┘
```

## How It Works

### Step 1: Data Loading

We use the **AG News** dataset from Hugging Face — 120,000 news articles across 4 categories:

| Category | Examples |
|----------|----------|
| World | Politics, international events |
| Sports | Games, tournaments, athletes |
| Business | Markets, companies, economy |
| Sci/Tech | Research, gadgets, software |

### Step 2: Tokenization (Text → Numbers)

Neural networks can't process text directly. We convert text to numbers using **Byte-Pair Encoding (BPE)**:

```
"Stock prices rose sharply"
         ↓ BPE Tokenizer
[Stock] [prices] [rose] [sharply]
         ↓ Vocabulary lookup
[17786, 4536, 8288, 17644]
```

BPE handles unknown words by breaking them into subwords:
```
"cryptocurrency" → ["crypt", "oc", "urrency"]
```

### Step 3: Sequence Grouping

For efficient training, we concatenate all articles and split into fixed-length chunks:

```
Article 1 tokens: [101, 202, 303, 404]
Article 2 tokens: [505, 606, 707, 808, 909]
Article 3 tokens: [111, 222, 333]

Concatenated: [101, 202, 303, 404, 505, 606, 707, 808, 909, 111, 222, 333]

Split into blocks of 4:
  Block 1: [101, 202, 303, 404]
  Block 2: [505, 606, 707, 808]
  Block 3: [909, 111, 222, 333]
```

**Why?** Padding individual articles wastes computation. Grouping maximizes GPU utilization.

### Step 4: Causal Language Modeling

The model learns to predict the **next token** given all previous tokens:

```
Input:    [The]  [stock] [market] [rose]
Target:   [stock] [market] [rose]  [today]
                ↑
        Model predicts this
```

At each position, the model outputs probabilities for all 50,257 vocabulary tokens. Training minimizes the difference between predictions and actual next tokens.

```
Position 1: "The" → Model predicts "stock" with 73% probability ✓
Position 2: "The stock" → Model predicts "market" with 81% probability ✓
Position 3: "The stock market" → Model predicts "rose" with 45% probability ✓
```

### Step 5: Batching

Instead of processing one sequence at a time, we process multiple sequences in parallel:

```
Without batching:              With batching (batch_size=4):
                              
[Seq 1] → GPU → Loss          [Seq 1]
[Seq 2] → GPU → Loss          [Seq 2] → GPU → Combined Loss
[Seq 3] → GPU → Loss          [Seq 3]
[Seq 4] → GPU → Loss          [Seq 4]

Time: 4x                       Time: 1x (4x faster!)
```

### Step 6: Optimization

We use **AdamW optimizer** with:
- **Learning rate warmup**: Start small, gradually increase to prevent early instability
- **Gradient clipping**: Cap gradients at 1.0 to prevent exploding gradients
- **Linear decay**: Gradually reduce learning rate for fine-grained convergence

```
Learning Rate Schedule:
     ↑
0.5e-4│      ╭───────────╮
     │     ╱             ╲
     │    ╱               ╲
     │   ╱                 ╲
0    │──╱                   ╲──────
     └─────────────────────────────►
       Warmup    Training    Decay
```

### Step 7: Generation

After training, we generate text using **autoregressive sampling**:

```
Prompt: "Breaking"

Step 1: P("Breaking" → ?) → Sample "news" (p=0.34)
Step 2: P("Breaking news" → ?) → Sample ":" (p=0.67)  
Step 3: P("Breaking news:" → ?) → Sample "The" (p=0.23)
Step 4: P("Breaking news: The" → ?) → Sample "Federal" (p=0.12)
...

Output: "Breaking news: The Federal Reserve announced..."
```

**Temperature** controls randomness:
- `temperature=0.1`: Conservative, repetitive (picks highest probability)
- `temperature=0.8`: Balanced creativity (default)
- `temperature=1.5`: Wild, potentially incoherent

## Model Architecture

**DistilGPT2** is a distilled version of GPT-2:

| Property | GPT-2 | DistilGPT2 |
|----------|-------|------------|
| Parameters | 124M | 82M |
| Layers | 12 | 6 |
| Hidden size | 768 | 768 |
| Speed | 1x | 1.6x |
| Quality | 100% | ~95% |

Architecture (simplified):
```
Input IDs → Embedding → [Transformer Block × 6] → Output Logits
                              │
                    ┌─────────┴─────────┐
                    │  Self-Attention   │
                    │        +          │
                    │   Feed-Forward    │
                    │        +          │
                    │   Layer Norm      │
                    └───────────────────┘
```

## Setup

```bash
# Clone and enter directory
git clone <repo-url>
cd news-lm-trainer

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**GPU Setup** (if CUDA not detected):
```bash
# Check your CUDA version
nvidia-smi

# Reinstall PyTorch with CUDA
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Run

```bash
python train.py
```

## Configuration

Edit variables at the top of `train.py`:

```python
MODEL_NAME = "distilgpt2"    # Model to fine-tune
BATCH_SIZE = 16              # Sequences per batch (↑ = faster, more VRAM)
BLOCK_SIZE = 128             # Tokens per sequence (↑ = more context, more VRAM)
EPOCHS = 2                   # Training passes over data
LEARNING_RATE = 5e-5         # Step size (↑ = faster learning, risk instability)
MAX_SAMPLES = 20000          # Dataset size (None = full 120k)
```

## Output

```
Using device: cuda
Loading AG News dataset...
Dataset size: 20000 samples
Loading tokenizer: distilgpt2
Tokenizing...
Grouping into 128-token sequences...
Created 15234 training sequences
Loading model: distilgpt2
Model parameters: 81.9M

Starting training for 2 epochs...
Epoch 1/2: 100%|██████████| 952/952 [02:34<00:00, loss=3.4521]
Epoch 1 - Avg Loss: 3.4521, Perplexity: 31.56

Epoch 2/2: 100%|██████████| 952/952 [02:31<00:00, loss=3.2108]
Epoch 2 - Avg Loss: 3.2108, Perplexity: 24.78

==================================================
SAMPLE GENERATION
==================================================

Prompt: Breaking news:
Output: Breaking news: The Federal Reserve announced today that interest 
rates will remain unchanged amid growing concerns about inflation...

Prompt: The stock market
Output: The stock market rallied on Thursday after strong earnings reports 
from major tech companies boosted investor confidence...

Prompt: Scientists discovered
Output: Scientists discovered a new species of deep-sea fish in the Pacific 
Ocean that can survive at depths exceeding 8,000 meters...
```

## Key Metrics

**Loss**: Cross-entropy between predicted and actual next tokens. Lower = better.

**Perplexity**: `e^loss` — Intuitively, how "surprised" the model is by the data.
- Perplexity 30 = Model is choosing between ~30 equally likely tokens
- Perplexity 10 = Model is more confident, ~10 likely candidates
- Lower perplexity = Better model

## Hardware Requirements

| Configuration | GPU VRAM | Training Time |
|---------------|----------|---------------|
| 20k samples, batch=16 | ~4 GB | ~5 min |
| 120k samples, batch=16 | ~4 GB | ~25 min |
| 120k samples, batch=32 | ~6 GB | ~15 min |


## References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [AG News Dataset](https://huggingface.co/datasets/ag_news)
- [DistilGPT2 Model Card](https://huggingface.co/distilgpt2)
- [Language Models are Unsupervised Multitask Learners (GPT-2 Paper)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)