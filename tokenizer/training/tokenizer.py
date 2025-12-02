import sentencepiece as spm
import time
import sys

# "data/en_raw.txt,data/bho_c4_18.txt" 32000 "sentp_tok" 1.0
if len(sys.argv) > 4:
    corpus_files = sys.argv[1]  # Comma-separated list of input files
    vocab_size = int(sys.argv[2])
    model_prefix = sys.argv[3]
    character_coverage = float(sys.argv[4])  # e.g., 1.0 for full coverage
else:
    print("Usage: python train_tokenizer.py <corpus_files> <vocab_size> <model_prefix>")
    sys.exit(1)

start = time.time()

# Train tokenizer
spm.SentencePieceTrainer.train(
    input=corpus_files,
    model_prefix=model_prefix,
    vocab_size=vocab_size, # 48000
    model_type="unigram",       
    character_coverage=character_coverage, # 1.0
    normalization_rule_name="identity",
    pad_id=0,
    unk_id=1,
    bos_id=-1,
    eos_id=-1,
    train_extremely_large_corpus=True,
    max_sentence_length=4192,
    input_sentence_size= 20000000, # Total (105492120)
    shuffle_input_sentence=True,
    num_threads=20
)

print(f"\nTokenizer saved as {model_prefix}.model and {model_prefix}.vocab")
print(f"Time taken: {(time.time() - start)/60:.2f} mins\n")

# Example usage
sp = spm.SentencePieceProcessor(model_file=f"{model_prefix}.model")
print(sp.encode("My name is Tokenizer.", out_type=str))
print(sp.encode("मेरा नाम टोकनाइज़र है |", out_type=str))
print(sp.encode("हमार नाम टोकनाइज़र ह|", out_type=str))
