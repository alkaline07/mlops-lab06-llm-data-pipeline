"""
Simple News Language Model Trainer
Fine-tune DistilGPT2 on AG News dataset
"""

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

# ============== CONFIGURATION ==============
MODEL_NAME = "distilgpt2"
BATCH_SIZE = 16
BLOCK_SIZE = 128
EPOCHS = 2
LEARNING_RATE = 5e-5
MAX_SAMPLES = 20000  # Set to None to use full dataset

# ============== DEVICE SETUP ==============
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============== LOAD DATA ==============
print("Loading AG News dataset...")
dataset = load_dataset("ag_news", split="train")

if MAX_SAMPLES:
    dataset = dataset.select(range(MAX_SAMPLES))
print(f"Dataset size: {len(dataset)} samples")

# ============== TOKENIZER ==============
print(f"Loading tokenizer: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# ============== TOKENIZE ==============
print("Tokenizing...")


def tokenize(examples):
    return tokenizer(examples["text"], truncation=False)


tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

# ============== GROUP INTO BLOCKS ==============
print(f"Grouping into {BLOCK_SIZE}-token sequences...")


def group_texts(examples):
    # Concatenate all tokens
    all_ids = sum(examples["input_ids"], [])
    all_masks = sum(examples["attention_mask"], [])

    # Truncate to multiple of block_size
    total_len = (len(all_ids) // BLOCK_SIZE) * BLOCK_SIZE
    all_ids = all_ids[:total_len]
    all_masks = all_masks[:total_len]

    # Split into chunks
    return {
        "input_ids": [all_ids[i:i + BLOCK_SIZE] for i in range(0, total_len, BLOCK_SIZE)],
        "attention_mask": [all_masks[i:i + BLOCK_SIZE] for i in range(0, total_len, BLOCK_SIZE)]
    }


lm_dataset = tokenized.map(group_texts, batched=True, batch_size=1000)
print(f"Created {len(lm_dataset)} training sequences")


# ============== DATALOADER ==============
def collate_fn(batch):
    input_ids = torch.tensor([x["input_ids"] for x in batch])
    return {"input_ids": input_ids, "labels": input_ids.clone()}


dataloader = DataLoader(lm_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

# ============== MODEL ==============
print(f"Loading model: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(device)

param_count = sum(p.numel() for p in model.parameters()) / 1e6
print(f"Model parameters: {param_count:.1f}M")

# ============== OPTIMIZER & SCHEDULER ==============
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(dataloader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)

# ============== TRAINING LOOP ==============
print(f"\nStarting training for {EPOCHS} epochs...")
print(f"Total batches per epoch: {len(dataloader)}")

model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

    for batch in pbar:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # Forward
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    print(f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}, Perplexity: {perplexity:.2f}")

# ============== SAVE MODEL ==============
print("\nSaving model...")
model.save_pretrained("./news_model")
tokenizer.save_pretrained("./news_model")
print("Model saved to ./news_model")

# ============== GENERATE SAMPLE ==============
print("\n" + "=" * 50)
print("SAMPLE GENERATION")
print("=" * 50)

model.eval()
prompts = ["Breaking news:", "The stock market", "Scientists discovered"]

for prompt in prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=60,
            do_sample=True,
            temperature=0.8,
            pad_token_id=tokenizer.eos_token_id
        )
    print(f"\nPrompt: {prompt}")
    print(f"Output: {tokenizer.decode(output[0], skip_special_tokens=True)}")

print("\nDone!")
