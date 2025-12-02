#!/bin/bash
set -e

FILE1=$1
FILE2=$2
FILE3=$3
ORDER=5            # 5-gram model
ARPA_OUT="model.arpa"
BIN_OUT="model.bin"
TMPDIR="tmp_kenlm"

mkdir -p "$TMPDIR"

COMBINED="combined.txt"
cat "$FILE1" "$FILE2" "$FILE3" > "$COMBINED"

echo "Training $ORDER-gram model..."
lmplz -o $ORDER \
      --prune 0 0 1 \
      --discount_fallback \
      --temp_prefix "$TMPDIR" \
      --memory 50% \
      < "$COMBINED" > "$ARPA_OUT"

build_binary -s "$ARPA_OUT" "$BIN_OUT"

echo "ARPA model: $ARPA_OUT"
echo "Binary model: $BIN_OUT"
