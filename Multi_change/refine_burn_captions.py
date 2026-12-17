import argparse, base64, glob, json, os, random, re
import numpy as np
from bert_score import score as bert_score
from gpt4o_change_captioning import GPT4oCaptionRefiner
from utils_tool.utils import get_eval_score
from dotenv import load_dotenv
load_dotenv()


def norm(s):
    s = re.sub(r"\s+", " ", s.lower().replace(",", " ")).strip()
    return s.rstrip(" .").strip()


def load_items(folder):
    items = []
    for f in sorted(glob.glob(os.path.join(folder, "*_cap.txt"))):
        stem = os.path.basename(f)[: -len("_cap.txt")]
        lines = open(f, encoding="utf-8").read().split("\n")
        pred = norm(lines[0].replace("pred_caption:", "", 1))
        refs = [norm(x) for x in re.split(r"\s{4,}", lines[1].replace("ref_caption:", "", 1)) if x.strip()]
        items.append((stem, pred, refs))
    return items


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def find_img(folder, split, ab, stem):
    hits = glob.glob(os.path.join(folder, split, ab, stem + ".*"))
    if not hits:
        raise FileNotFoundError(f"{ab} image for {stem}")
    return hits[0]


def evaluate(items, caps):
    hyps = [c.split() for c in caps]
    refs = [[r.split() for r in it[2]] for it in items]
    sc = get_eval_score(refs, hyps)
    _, _, f1 = bert_score(caps, [it[2] for it in items], lang="en", verbose=False)
    return sc["Bleu_4"], sc["CIDEr"], f1.mean().item()


ap = argparse.ArgumentParser()
ap.add_argument("--cap_folder", required=True)  # predict_results/<checkpoint name>
ap.add_argument("--data_folder", default="./data/BurnScar-Change-dataset/images")
ap.add_argument("--split", default="test")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--limit", type=int, default=0)  # pilot: random subset of N tiles
a = ap.parse_args()

items = load_items(a.cap_folder)
if a.limit:
    items = sorted(random.Random(0).sample(items, a.limit))
out_dir = os.path.join(a.cap_folder, "refined" + (f"_pilot{a.limit}" if a.limit else ""))
os.makedirs(out_dir, exist_ok=True)
refiner = GPT4oCaptionRefiner(temperature=0.2)

sup = evaluate(items, [it[1] for it in items])
print(f"Tiles {len(items)} | supervised  BLEU-4 {sup[0]:.4f}  CIDEr-D {sup[1]:.4f}  BERTScore {sup[2]:.4f}")

results, all_caps = [], []
for k in range(1, a.runs + 1):
    path = os.path.join(out_dir, f"refined_run{k}.json")
    caps = json.load(open(path)) if os.path.exists(path) else {}
    for i, (stem, pred, refs) in enumerate(items):
        if stem in caps:
            continue
        A = b64(find_img(a.data_folder, a.split, "A", stem))
        B = b64(find_img(a.data_folder, a.split, "B", stem))
        caps[stem] = norm(refiner.refine(A, B, pred, dataset="BurnScar-Change"))
        if i % 20 == 0:
            json.dump(caps, open(path, "w"), indent=1)
            print(f"run {k}: {i + 1}/{len(items)}")
    json.dump(caps, open(path, "w"), indent=1)
    r = evaluate(items, [caps[it[0]] for it in items])
    results.append(r)
    all_caps.append(caps)
    print(f"run {k} refined  BLEU-4 {r[0]:.4f}  CIDEr-D {r[1]:.4f}  BERTScore {r[2]:.4f}")

m, s = np.mean(results, 0), (np.std(results, 0, ddof=1) if len(results) > 1 else np.zeros(3))
print(f"refined mean over {len(results)} runs  BLEU-4 {m[0]:.4f}±{s[0]:.4f}  CIDEr-D {m[1]:.4f}±{s[1]:.4f}  BERTScore {m[2]:.4f}±{s[2]:.4f}")

with open(os.path.join(out_dir, "qualitative_sample.txt"), "w", encoding="utf-8") as f:
    for idx in random.Random(0).sample(range(len(items)), min(20, len(items))):
        stem, pred, refs = items[idx]
        f.write(f"{stem}\n  supervised: {pred}\n  refined:    {all_caps[0][stem]}\n  reference:  {refs[0]}\n\n")