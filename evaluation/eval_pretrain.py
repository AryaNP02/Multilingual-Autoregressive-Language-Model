import math
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    Qwen3Config, Qwen3ForCausalLM,
    AutoTokenizer, DataCollatorForLanguageModeling
)
from safetensors.torch import load_file
import evaluate
import numpy as np
import sys

BLOCK_SIZE = 512
BATCH_SIZE = 20   # match training

if len(sys.argv) > 1:
    data_dir = sys.argv[1]
else:
    print("Please provide data directory as argument.")
    sys.exit(1)

config = Qwen3Config.from_pretrained(
    "Qwen/Qwen3-0.6B",
    vocab_size=48002,
    hidden_size=512,
    num_hidden_layers=18,
    intermediate_size=2048,
    use_cache=False,
)

model = Qwen3ForCausalLM(config)
state_dict = load_file(f"{data_dir}/model.safetensors")
print(f"Parameters: {model.num_parameters()/1e6:.2f} M")
missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("Loaded state dict. Missing:", missing, "Unexpected:", unexpected)

tokenizer = AutoTokenizer.from_pretrained(
    data_dir,
    trust_remote_code=True,
    padding_side="right"
)

model.resize_token_embeddings(len(tokenizer))
model.config.pad_token_id = tokenizer.pad_token_id
model.config.bos_token_id = tokenizer.bos_token_id
model.config.eos_token_id = tokenizer.eos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id
model.generation_config.bos_token_id = tokenizer.bos_token_id
model.generation_config.eos_token_id = tokenizer.eos_token_id

print("Loaded tokenizer.model")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
model.eval()

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False, 
    pad_to_multiple_of=8,
)

accuracy = evaluate.load("accuracy")

def evaluate_model(model, tokenizer, test_file, device="cuda"):
    dataset = load_dataset("text", data_files={"test": test_file})["test"]

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=BLOCK_SIZE,
        )

    dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    dataset.set_format(type="torch")

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=data_collator)

    total_loss, num_batches = 0, 0
    preds_all, labels_all = [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {test_file}", leave=False):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            logits = outputs.logits
            labels = batch["labels"]

            total_loss += loss.item()
            num_batches += 1

            preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()

            preds_all.extend(preds.flatten().tolist())
            labels_all.extend(labels.flatten().tolist())

    avg_loss = total_loss / num_batches
    ppl = math.exp(avg_loss)

    # compute accuracy ignoring masked (-100) labels
    mask = np.array(labels_all) != -100
    acc = accuracy.compute(
        predictions=np.array(preds_all)[mask],
        references=np.array(labels_all)[mask]
    )["accuracy"]

    return {
        "loss": avg_loss,
        "ppl": ppl,
        "acc": acc,
        "num_samples": len(dataset)
    }

test_files = {
    "bho": f"{data_dir}/bho_clean2_test.txt",
    "en": f"{data_dir}/en_clean2_test.txt",
    "hi": f"{data_dir}/hi_clean2_test.txt",
}

results = {}
total_samples, weighted_loss, weighted_acc = 0, 0, 0

for lang, path in test_files.items():
    res = evaluate_model(model, tokenizer, path, device=device)
    results[lang] = res
    print(f"\n{lang.upper()} -> Loss: {res['loss']:.4f}, PPL: {res['ppl']:.2f}, Acc: {res['acc']:.4f}")
    print(f"num_samples: {res['num_samples']}")
    total_samples += res["num_samples"]
    weighted_loss += res["loss"] * res["num_samples"]
    weighted_acc += res["acc"] * res["num_samples"]

overall_loss = weighted_loss / total_samples
overall_acc = weighted_acc / total_samples
results["overall"] = {
    "loss": overall_loss,
    "ppl": math.exp(overall_loss),
    "acc": overall_acc
}

print("\n=== Overall Results ===")
print(f"Loss: {results['overall']['loss']:.4f}, PPL: {results['overall']['ppl']:.2f}, Acc: {results['overall']['acc']:.4f}")
