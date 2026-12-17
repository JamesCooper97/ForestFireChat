import sys, glob, os, re
from bert_score import score

folder = sys.argv[1]  # e.g. predict_results/BurnScar-Change_..._epo_15_..._Bleu4_60320
preds, refs = [], []
for f in sorted(glob.glob(os.path.join(folder, "*_cap.txt"))):
    lines = open(f, encoding="utf-8").read().split("\n")
    pred = lines[0].replace("pred_caption:", "", 1).strip()
    ref_raw = lines[1].replace("ref_caption:", "", 1)
    r = [x.strip().rstrip(".").strip() for x in re.split(r"\s{4,}", ref_raw) if x.strip()]
    preds.append(pred)
    refs.append(r)

P, R, F1 = score(preds, refs, lang="en", verbose=True)  # best match over the 5 references
print(f"Tiles: {len(preds)}  BERTScore P {P.mean():.4f}  R {R.mean():.4f}  F1 {F1.mean():.4f}")