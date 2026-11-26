
"""LAB 3 - Real pretrained tokenizers:
GPT-2 (BPE), multilingual BERT (WordPiece), XLM-R (SentencePiece).

Needs internet the FIRST time to download tokenizer files.
Run: py lab3_pretrained_comparison.py
"""

import sys
from transformers import AutoTokenizer
from corpus import TEST_TEXTS

sys.stdout.reconfigure(encoding="utf-8")

MODELS = {
    "BPE - GPT-2": "gpt2",
    "WordPiece - mBERT": "bert-base-multilingual-cased",
    "SentencePiece - XLM-R": "xlm-roberta-base",
}

loaded = {}

for label, model_name in MODELS.items():
    print(f"Loading {label} ...")
    try:
        loaded[label] = AutoTokenizer.from_pretrained(model_name)
    except OSError:
        sys.exit(
            f"\nCould not download '{model_name}'. "
            "Check your internet connection and run again."
        )

summary = []

for language, text in TEST_TEXTS.items():
    print("\n" + "=" * 70)
    print(f"{language}: {text}")
    print(f"Characters: {len(text)}   UTF-8 bytes: {len(text.encode('utf-8'))}")
    print("=" * 70)

    row = [language, len(text)]

    for label, tok in loaded.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        tokens = tok.convert_ids_to_tokens(ids)
        row.append(len(ids))

        print(f"\n{label}")
        print(f" Tokens : {tokens}")
        print(f" IDs    : {ids}")
        print(f" Count  : {len(ids)}")

    summary.append(row)

print("\nSUMMARY - number of tokens")
print(
    f"{'Language':10s}{'Chars':>7s}"
    + "".join(f"{label:>24s}" for label in loaded)
)

for row in summary:
    print(
        f"{row[0]:10s}{row[1]:7d}"
        + "".join(f"{number:24d}" for number in row[2:])
    )

print(
    "\nGPT-2 shows odd symbols for Telugu/Hindi because "
    "it works on raw UTF-8 bytes, not characters."
)
