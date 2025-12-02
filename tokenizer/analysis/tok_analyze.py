import sentencepiece as spm
from collections import Counter
import re
import sys
import pandas as pd
from tqdm import tqdm

if len(sys.argv) > 4:
    SPM = sys.argv[1] 
    EN_CORPUS = sys.argv[2]
    HI_CORPUS = sys.argv[3]
    BHO_CORPUS = sys.argv[4]
else:
    print("Usage: python tok_analyze.py <spm_model_prefix> <en_corpus> <hi_corpus> <bho_corpus>")
    sys.exit(1)

SPM_MODEL = f"{SPM}.model"
SPM_VOCAB = f"{SPM}.vocab"
OUTPUT = f"{SPM}_analysis.txt"

files = {
    "en": EN_CORPUS or None,
    "hi": HI_CORPUS or None,
    "bho": BHO_CORPUS or None,
}

sp = spm.SentencePieceProcessor()
sp.load(SPM_MODEL)

# Load vocab set for quick lookup
with open(SPM_VOCAB, "r", encoding="utf-8") as f:
    vocab = set([line.split("\t")[0] for line in f if line.strip()])

def clean_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    return text

def analyze_file(filepath, lang_label, max_lines=None):
    total_words = 0
    covered_words = 0
    total_tokens = 0
    total_chars_in_tokens = 0
    token_lengths = Counter()

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for i, line in enumerate(tqdm(f, desc=f"Analyzing {lang_label} ")):
                if max_lines and i >= max_lines:
                    break

                # line = clean_text(line)
                if not line:
                    continue

                words = line.split()
                total_words += len(words)

                # word coverage
                for w in words:
                    if any(t in vocab for t in sp.encode(w, out_type=str)):
                        covered_words += 1

                # tokenization
                tokens = sp.encode(line, out_type=str)
                total_tokens += len(tokens)
                total_chars_in_tokens += sum(len(t) for t in tokens)

                for t in tokens:
                    token_lengths[len(t)] += 1

            stats = {
                "language": lang_label,
                "total_words": total_words,
                "covered_words": covered_words,
                "word_vocab_coverage": (covered_words / total_words) if total_words > 0 else 0,
                "total_tokens": total_tokens,
                "tokens_per_word": (total_tokens / total_words) if total_words > 0 else 0,
                "avg_chars_per_token": (total_chars_in_tokens / total_tokens) if total_tokens > 0 else 0,
                "avg_token_length": (sum(l * c for l, c in token_lengths.items()) / total_tokens) if total_tokens > 0 else 0,
                "oov_rate": ((total_words - covered_words) / total_words) if total_words > 0 else 0,
            }

            return stats

    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

all_stats = []
combined_stats = {
    "total_words": 0,
    "total_tokens": 0,
}

for lang, path in files.items():
    stats = analyze_file(path, lang)
    if stats:
        all_stats.append(stats)
        print(f"\nStats for {lang}:\n{stats}\n")

        # accumulate for overall
        combined_stats["total_words"] += stats["total_words"]
        combined_stats["total_tokens"] += stats["total_tokens"]

# Overall stats
if combined_stats["total_tokens"] > 0 and combined_stats["total_words"] > 0:
    overall = {
        "language": "overall",
        "total_words": combined_stats["total_words"],
        "covered_words": sum(s["covered_words"] for s in all_stats),
        "word_vocab_coverage": sum(s["covered_words"] for s in all_stats) / combined_stats["total_words"],
        "total_tokens": combined_stats["total_tokens"],
        "tokens_per_word": combined_stats["total_tokens"] / combined_stats["total_words"],
        "avg_chars_per_token": sum(s["avg_chars_per_token"] * s["total_tokens"] for s in all_stats) / combined_stats["total_tokens"],
        "avg_token_length": sum(s["avg_token_length"] * s["total_tokens"] for s in all_stats) / combined_stats["total_tokens"],
        "oov_rate": sum((s["total_words"] - s["covered_words"]) for s in all_stats) / combined_stats["total_words"],
    }
    all_stats.append(overall)

# Results
df = pd.DataFrame(all_stats)
print("\n"+df.to_string(index=False))

df.to_csv(OUTPUT, sep='\t', index=False)
