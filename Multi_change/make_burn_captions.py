"""Rule-based captions for BurnScar-Change.

Writes five captions per tile from the burned-area mask alone (size, number and
spread of patches, location in a 3 x 3 grid). No metadata (region, year) is used,
so geographic context is left for the refinement step to add.

Run from the Multi_change folder:
    python make_burn_captions.py

Outputs (the existing vocab.json and metadata.json are left untouched):
    data/BurnScar-Change/tokens/<tile>.txt   five token lists per tile
    data/BurnScar-Change/vocab_burn.json
    data/BurnScar-Change/metadata_burn.json
    data/BurnScar-Change-dataset/BurnChatcaptions.json   raw sentences
"""
import argparse
import csv
import json
import os
import random
from collections import Counter

import cv2
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="./data/BurnScar-Change-dataset")
parser.add_argument("--out", default="./data/BurnScar-Change")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--min_patch", type=int, default=30, help="ignore patches below this many pixels")
args = parser.parse_args()

NOCHANGE = "the scene is the same as before"
GRID = [["top-left", "top-center", "top-right"],
        ["middle-left", "center", "middle-right"],
        ["bottom-left", "bottom-center", "bottom-right"]]
SPECIAL = {"<NULL>": 0, "<UNK>": 1, "<START>": 2, "<END>": 3}


def size_word(frac):
    if frac < 0.02:
        return "very small"
    if frac < 0.10:
        return "small"
    if frac < 0.25:
        return "moderate"
    if frac < 0.50:
        return "large"
    return "extensive"


def join_words(items):
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def describe(label, rng):
    """Return five captions for one binary label image."""
    mask = (label > 0).astype(np.uint8)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= args.min_patch]
    if not keep:
        return [NOCHANGE] * 5, {"size": "none"}
    areas = np.array([stats[i, cv2.CC_STAT_AREA] for i in keep], dtype=float)
    clean = np.isin(comp, keep)
    total_px = clean.size
    frac = clean.sum() / total_px
    size = size_word(frac)
    article = "an" if size[0] in "aeiou" else "a"

    # location: share of burned pixels in each cell of a 3 x 3 grid
    h, w = clean.shape
    shares = []
    for r in range(3):
        for c in range(3):
            cell = clean[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3]
            shares.append((cell.sum() / max(clean.sum(), 1), GRID[r][c]))
    shares.sort(reverse=True)
    main = [name for s, name in shares if s >= 0.15][:3] or [shares[0][1]]
    wide = sum(1 for s, _ in shares if s >= 0.10) >= 6

    if wide:
        loc_opts = ["spread across most of the scene", "extending across much of the scene"]
    else:
        loc = join_words(main)
        loc_opts = [f"largely concentrated in the {loc} sections",
                    f"primarily occurring in the {loc} regions",
                    f"mainly located across the {loc} areas"]

    # patches: number, size and variation in size
    count = len(keep)
    cv = areas.std() / areas.mean() if count > 1 else 0.0
    var = "similar" if cv < 0.5 else "moderately varied" if cv < 1.2 else "highly varied"
    med = np.median(areas) / total_px
    psize = "small" if med < 0.01 else "medium-sized" if med < 0.05 else "large"
    if count == 1:
        patch_opts = ["forming a single contiguous patch",
                      "occurring as one continuous patch",
                      "consisting of one connected patch"]
    elif count <= 4:
        patch_opts = [f"found in a few {psize} patches which are {var} in size",
                      f"occurring in a few {psize} patches which are {var} in size"]
    else:
        patch_opts = [f"found scattered in numerous {psize} patches which are {var} in size",
                      f"occurring in many {psize} patches which are {var} in size"]

    change_opts = [f"{article} {size} burn scar is visible",
                   f"{article} {size} burned area is detected",
                   f"{article} {size} area of fire damage is observed",
                   f"{article} {size} burn scar is apparent"]

    orders = ["c p l", "l c", "c l", "c p", "l c p"]
    candidates = set()
    for _ in range(200):
        o = rng.choice(orders)
        parts = {"c": rng.choice(change_opts), "p": rng.choice(patch_opts), "l": rng.choice(loc_opts)}
        candidates.add(" ".join(parts[k] for k in o.split()))
        if len(candidates) >= 12:
            break
    caps = sorted(candidates)
    rng.shuffle(caps)
    caps = caps[:5]
    while len(caps) < 5:        # tiles with very few possible variants
        caps.append(caps[len(caps) % len(caps)])
    return caps, {"size": size, "patches": count, "cells": main}


def tokenize(s):
    toks = []
    for t in s.lower().split():
        t = t.replace(",", " , ").replace(";", " ; ").replace(".", "").replace("?", "")
        toks.extend(x for x in t.split(" ") if x)
    return ["<START>"] + toks + ["<END>"]


def main():
    with open(os.path.join(args.dataset, "tiles.csv")) as fh:
        tiles = list(csv.DictReader(fh))
    img_root = os.path.join(args.dataset, "images")
    tok_dir = os.path.join(args.out, "tokens")
    os.makedirs(tok_dir, exist_ok=True)

    raw, tokens_by_split, summary = [], {"train": [], "val": [], "test": []}, Counter()
    max_length = 0
    for row in tiles:
        name, split = row["filename"], row["split"]
        label = cv2.imread(os.path.join(img_root, split, "label", name), cv2.IMREAD_GRAYSCALE)
        if label is None:
            raise FileNotFoundError(f"missing label for {name}")
        caps, info = describe(label, random.Random(f"{args.seed}-{name}"))
        toks = [tokenize(c) for c in caps]
        max_length = max(max_length, max(len(t) for t in toks))
        tokens_by_split[split].append(toks)
        summary[(split, info["size"])] += 1
        raw.append({"filename": name, "split": split, "sentences": [{"raw": c} for c in caps]})
        with open(os.path.join(tok_dir, name.split(".")[0] + ".txt"), "w") as fh:
            fh.write(json.dumps(toks))

    # vocabulary from all captions, as in preprocess_data.py (captions are a fixed
    # function of the mask, so this adds no information about the test labels)
    counts = Counter(t for sp in tokens_by_split.values() for toks in sp for cap in toks for t in cap)
    vocab = dict(SPECIAL)
    for tok in sorted(counts):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    with open(os.path.join(args.out, "vocab_burn.json"), "w") as fh:
        json.dump(vocab, fh)
    with open(os.path.join(args.out, "metadata_burn.json"), "w") as fh:
        json.dump({"max_length": max_length}, fh)
    with open(os.path.join(args.dataset, "BurnChatcaptions.json"), "w") as fh:
        json.dump({"images": raw}, fh, indent=1)

    print(f"tiles: {len(tiles)}  vocabulary: {len(vocab)} tokens  max_length: {max_length}")
    for sp in ("train", "val", "test"):
        print(sp, {k[1]: v for k, v in sorted(summary.items()) if k[0] == sp})
    for r in raw[:3]:
        print(r["filename"], "|", r["sentences"][0]["raw"])


if __name__ == "__main__":
    main()