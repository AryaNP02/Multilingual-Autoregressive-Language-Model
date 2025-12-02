import re
import html
import time
import unicodedata
import nltk
from indicnlp.tokenize import sentence_tokenize
from tqdm import tqdm
import hashlib
import sys

URL_RE = re.compile(r"http\S+")
MENTION_RE = re.compile(r"@\w+")
WHITELIST_RE = re.compile(
    r"[^ऀ-ॿA-Za-z0-9\s.,!?;:'\"+\-*/=^%()\u2070-\u209F\u2200-\u22FF]"
)
ESSENTIAL_CHARS_RE = re.compile(r"[ऀ-ॿA-Za-z0-9]")
STRAY_HYPHEN_RE = re.compile(r"(?<!\w)-+(?!\w)")    # hyphens not in words/math
NOISE_RE = re.compile(r"(?:['\".]+\s*){2,}")        # only quotes/dots/spaces
FLOATING_COMMA_RE = re.compile(r"\s*,\s*")          # commas with only spaces
MULTISPACE_RE = re.compile(r"\s+")                  # collapse spaces
REPEATED_PUNCT_RE = [
    (re.compile(r"[.]{2,}"), " "),
    (re.compile(r"[']{2,}"), " "),
    (re.compile(r'["]{2,}'), '"'),
    (re.compile(r"[!]{2,}"), " "),
    (re.compile(r"[?]{2,}"), "?"),
]

# Mapping for Devanagari digits to Arabic digits
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

def normalize_digits(text, lang):
    if lang in ["hi", "bho"]:
        return text.translate(DEVANAGARI_DIGITS)
    return text

def clean_text(text, lang="en"):
    # Normalize
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)

    # Convert digits (if needed)
    text = normalize_digits(text, lang)

    # Remove unwanted chars
    text = WHITELIST_RE.sub(" ", text)
    if not ESSENTIAL_CHARS_RE.search(text):
        return ""

    # Noise cleaning
    text = STRAY_HYPHEN_RE.sub(" ", text)
    text = NOISE_RE.sub(" ", text)
    text = FLOATING_COMMA_RE.sub(", ", text) 

    # Fix repeated punctuation inside words
    for regex, replacement in REPEATED_PUNCT_RE:
        text = regex.sub(replacement, text)

    # Final cleanup
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text

def hash_line(line):
    return hashlib.md5(line.encode("utf-8")).hexdigest()

def deduplicate(lines):
    seen = set()
    deduped = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            deduped.append(line)
    return deduped

def segment_sentences(text, lang):
    if lang == "en":
        return nltk.sent_tokenize(text)
    else:
        return sentence_tokenize.sentence_split(text, lang="hi")

def fast_segment_sentences(text, lang):
    if lang == "en":
        sentences = re.split(r'(?<=[.?!])\s+', text.strip())
    else:
        sentences = re.split(r'(?<=[.।?!])\s+', text.strip())

    return [s.strip() for s in sentences if s.strip()]

def preprocess_corpus(input_file, output_file, lang):
    seen = set()
    with open(input_file, "r", encoding="utf-8") as fin, open(output_file, "w", encoding="utf-8") as fout:
        for raw_line in tqdm(fin, desc=f"Processing {lang} corpus"):
            # Clean the text
            cleaned_line = clean_text(raw_line, lang)
            if not cleaned_line:
                continue
            
            # Deduplicate lines
            h = hash_line(cleaned_line)
            if h in seen:
                continue
            seen.add(h)

            # Segment sentences
            sentences = segment_sentences(cleaned_line, lang)
            for sent in sentences:
                # Final cleanup
                if ESSENTIAL_CHARS_RE.search(sent):
                    fout.write(sent.strip() + "\n")

if sys.argv[1:]:
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    lang = sys.argv[3] if len(sys.argv) > 3 else "en"

t  = time.time()
preprocess_corpus(input_file=input_file, output_file=output_file, lang=lang)
print(f"\nTotal time taken: {(time.time() - t)/60:.2f} mins")

# sort output_file.txt | uniq > output_file2.txt
