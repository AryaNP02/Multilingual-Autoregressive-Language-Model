import kenlm
import math
import numpy as np
from tqdm import tqdm

arpa_path = "model.arpa"
model = kenlm.Model(arpa_path)

def evaluate_kenlm(test_file):

    total_loss, num_sentences = 0.0, 0

    with open(test_file, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Evaluating {test_file}", leave=False):
            tokens = line.strip().split()
            if not tokens:
                continue
            num_sentences += 1

            # log probability of full sentence
            logprob = model.score(" ".join(tokens), bos=True, eos=True)
            length = len(tokens)

            # per-sentence average NLL
            loss = -logprob / length
            total_loss += loss

    avg_loss = total_loss / num_sentences
    ppl = math.exp(avg_loss)

    return {
        "loss": avg_loss,
        "ppl": ppl,
        "num_samples": num_sentences
    }

test_files = {
    "en": f"data/en_clean2_test.txt",
    "hi": f"data/hi_clean2_test.txt",
    "bho": f"data/bho_clean2_test.txt",
}

results = {}
total_samples, weighted_loss = 0, 0
for lang, path in test_files.items():
    res = evaluate_kenlm(path)
    results[lang] = res
    print(f"{lang.upper()} -> Loss: {res['loss']:.4f}, PPL: {res['ppl']:.4f}")

    total_samples += res["num_samples"]
    weighted_loss += res["loss"] * res["num_samples"]

# Weighted overall (by tokens)
overall_loss = weighted_loss / total_samples
overall = {
    "loss": overall_loss,
    "ppl": math.exp(overall_loss),
}
results["overall"] = overall

print("\n=== Overall Results ===")
print(f"Loss: {overall['loss']:.4f}, PPL: {overall['ppl']:.4f}")
