from transformers import (
    Qwen3Config, Qwen3ForCausalLM,
    LlamaTokenizer, DataCollatorForLanguageModeling,
    TrainingArguments, Trainer, TrainerCallback
)
from datasets import load_dataset
import sys
import os
from transformers.trainer_utils import get_last_checkpoint
import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

# Model Config & Initialization
ref_model_name = "Qwen/Qwen3-0.6B"
VOCAB_SIZE = 48000
HIDDEN_SIZE = 512
FNN_DIM = 4*512
NUM_HIDDEN_LAYERS = 18

if len(sys.argv) > 3:
    CORPUS_PATH = sys.argv[1]
    TOK = sys.argv[2]
    OUTPUT_DIR = sys.argv[3]
else:
    print("Usage: python pretraining.py <corpus_path> <tokenizer_prefix> <output_dir>")
    sys.exit(1)

val_files = [CORPUS_PATH + file for file in ["en_clean2_validation.txt","hi_clean2_validation.txt","bho_clean2_validation.txt"]]
# train_files = val_files
train_files = [CORPUS_PATH + file for file in ["en_clean2_train.txt","hi_clean2_train.txt","bho_clean2_train.txt"]]


config = Qwen3Config.from_pretrained(
    ref_model_name,
    vocab_size = VOCAB_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_hidden_layers=NUM_HIDDEN_LAYERS,
    intermediate_size=FNN_DIM,
    use_cache = False
)
model = Qwen3ForCausalLM(config=config)

print(f"Parameters: {model.num_parameters()/1e6:.2f} M")

# Load and Add Tokenizer
tokenizer = LlamaTokenizer(
    vocab_file=f"{TOK}.model", 
    unk_token="<unk>",
    pad_token="<pad>",
)
if len(tokenizer) != model.config.vocab_size:
    model.resize_token_embeddings(len(tokenizer))

model.config.pad_token_id = tokenizer.pad_token_id
model.config.bos_token_id = tokenizer.bos_token_id
model.config.eos_token_id = tokenizer.eos_token_id

print("Loaded tokenizer")

# Load training and validation data
dataset = load_dataset("text", 
        data_files={
            "train": train_files, 
            "validation": val_files
        }
)

def tokenize_function_train(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
    )

def tokenize_function_eval(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
    )

train_dataset = dataset["train"].map(
    tokenize_function_train,
    batched=True,
    num_proc=10,
    remove_columns=["text"]
)

eval_dataset = dataset["validation"].map(
    tokenize_function_eval,
    batched=True,
    num_proc=10,
    remove_columns=["text"],
)

train_dataset.set_format(type="torch")
eval_dataset.set_format(type="torch")

print(f"train_dataset: {train_dataset.shape}")
print(f"eval_dataset: {eval_dataset.shape}\n")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # Causal LM
    pad_to_multiple_of=8,
)

EVAL_BATCH_SIZE = 20
EVAL_STEPS = 12000
def quick_eval(model, dataset, n_batches=2000):
    model.eval()
    start_time = time.time()
    dataloader = DataLoader(dataset, batch_size=EVAL_BATCH_SIZE, collate_fn=data_collator, num_workers=4)
    losses = []
    n_samples = 0

    for i, batch in tqdm(enumerate(dataloader)):
        if i >= n_batches:
            break
        n_samples += batch["input_ids"].shape[0]
        batch = {k: v.to(model.device) for k, v in batch.items()}
        with torch.no_grad():
            out = model(**batch)
            losses.append(out.loss.item())
    
    elapsed = time.time() - start_time
    model.train()
    if len(losses) == 0:
        return None, None
    mean_loss = sum(losses) / len(losses)
    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = float("inf")

    samples_per_second = n_samples / elapsed if elapsed > 0 else 0.0
    print(f"\nEval ({n_samples}):")
    print(f"mean_loss: {mean_loss}, perplexity: {perplexity}, samples_per_second: {samples_per_second}\n")
    return mean_loss, perplexity, samples_per_second

class EvalCallback(TrainerCallback):
    def __init__(self, eval_dataset, eval_steps=1000, n_batches=200):
        self.eval_dataset = eval_dataset
        self.eval_steps = eval_steps
        self.n_batches = n_batches

    def on_train_begin(self, args, state, control, **kwargs):
        print(f"Evaluation batches: {self.n_batches}")

        model = kwargs["model"]
        eval_loss, eval_ppl, samples_per_second = quick_eval(model, self.eval_dataset, n_batches=self.n_batches)
        if eval_loss is not None:
            print(f"Initial eval - Loss: {eval_loss:.4f}, Perplexity: {eval_ppl:.4f}, Samples/sec: {samples_per_second:.2f}")

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.eval_steps == 0 and state.global_step > 0:
            model = kwargs["model"]
            eval_loss, eval_ppl, samples_per_second = quick_eval(model, self.eval_dataset, n_batches=self.n_batches)
            if eval_loss is not None:
                print(f"Step {state.global_step} - Loss: {eval_loss:.4f}, Perplexity: {eval_ppl:.4f}, Samples/sec: {samples_per_second:.2f}")
        return control

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    save_total_limit = 2,
    eval_strategy="no",           
    save_strategy="steps",
    save_steps=1*EVAL_STEPS,
    per_device_train_batch_size=20,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=4,
    fp16=True,
    gradient_checkpointing=True,
    logging_steps=1500,
    logging_first_step=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[EvalCallback(
        eval_dataset,
        eval_steps=EVAL_STEPS,
        n_batches=30000,
    )],
    data_collator=data_collator,
)

last_checkpoint = None
if os.path.isdir(training_args.output_dir):
    last_checkpoint = get_last_checkpoint(training_args.output_dir)

if last_checkpoint:
    print(f"\nResuming from checkpoint: {last_checkpoint}\n")
    trainer.train(resume_from_checkpoint=last_checkpoint)
else:
    print("\nStarting training from scratch...\n")
    trainer.train()

trainer.save_model(f"{OUTPUT_DIR}/final")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")