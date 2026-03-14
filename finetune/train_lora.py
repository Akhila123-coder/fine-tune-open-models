import json
import os

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)

from peft import LoraConfig, get_peft_model

# -----------------------------
# Model
# -----------------------------
model_name = "microsoft/phi-3-mini-4k-instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto"
)

# -----------------------------
# Load dataset
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(BASE_DIR, "dataset", "train.json")

with open(dataset_path) as f:
    data = json.load(f)

texts = [
    f"### Instruction:\n{d['instruction']}\n### Response:\n{d['response']}"
    for d in data
]

dataset = Dataset.from_dict({"text": texts})

# -----------------------------
# Tokenization
# -----------------------------
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )

    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


dataset = dataset.map(tokenize)

# -----------------------------
# LoRA config
# -----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["qkv_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

# -----------------------------
# Training config
# -----------------------------
training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "model"),
    per_device_train_batch_size=1,
    num_train_epochs=1,
    logging_steps=1,
    save_strategy="no"
)

# -----------------------------
# Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()

# -----------------------------
# Save model
# -----------------------------
model.save_pretrained(os.path.join(BASE_DIR, "model"))
tokenizer.save_pretrained(os.path.join(BASE_DIR, "model"))