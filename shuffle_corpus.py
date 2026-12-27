"""Deduplicate and deterministically shuffle Q&A blocks in corpus_vi.txt.

Creates a backup in backups/ before writing.
"""
import os
import random
import re
import shutil
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(ROOT, "corpus_vi.txt")
BACKUP_ROOT = os.path.join(ROOT, "backups")


def shuffle_corpus(seed=42):
    if not os.path.exists(CORPUS_PATH):
        raise FileNotFoundError(f"Missing {CORPUS_PATH}")

    os.makedirs(BACKUP_ROOT, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_path = os.path.join(BACKUP_ROOT, f"corpus_vi.pre_shuffle_{stamp}.txt")
    shutil.copy2(CORPUS_PATH, bak_path)

    with open(CORPUS_PATH, "r", encoding="utf-8-sig", errors="replace") as f:
        raw = f.read().replace("\ufeff", "")

    seen = set()
    blocks = []
    for block in re.split(r"\n\s*\n+", raw):
        clean = block.strip()
        if not clean:
            continue
        key = re.sub(r"\s+", " ", clean.lower())
        if key in seen:
            continue
        seen.add(key)
        blocks.append(clean)

    rng = random.Random(seed)
    rng.shuffle(blocks)

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n")

    print(f"[BACKUP] {bak_path}")
    print(f"[OK] Deduplicated & shuffled {len(blocks)} blocks (seed={seed}) -> {CORPUS_PATH}")
    return len(blocks)


if __name__ == "__main__":
    shuffle_corpus()
