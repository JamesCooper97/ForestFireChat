import argparse, glob, os, re
from bert_score import score as bert_score
from utils_tool.utils import get_eval_score


def norm(s):
    s = re.sub(r"\s+", " ", s.lower().replace(",", " ")).strip()
    return s.rstrip(" .").strip()


ap = argparse.ArgumentParser()
ap.add_argument("--pred_folder", required=True)  # predict_results_mci\<Forest-Change_model>
ap.add_argument("--ref_folder", required=True)   # BurnChat test folder with correct references
a = ap.parse_args()

preds, refs = [], []
for f in sorted(glob.glob(os.path.join(a.ref_folder, "*_cap.txt"))):
    g = os.path.join(a.pred_folder, os.path.basename(f))
    pl = open(g, encoding="utf-8").read().split("\n")
    rl = open(f, encoding="utf-8").read().split("\n")
    preds.append(norm(pl[0].replace("pred_caption:", "", 1)))
    refs.append([norm(x) for x in re.split(r"\s{4,}", rl[1].replace("ref_caption:", "", 1)) if x.strip()])

sc = get_eval_score([[r.split() for r in rs] for rs in refs], [p.split() for p in preds])
_, _, f1 = bert_score(preds, refs, lang="en", verbose=False)
print(f"Tiles {len(preds)}  BLEU-4 {sc['Bleu_4']:.4f}  CIDEr-D {sc['CIDEr']:.4f}  BERTScore {f1.mean().item():.4f}")
print("Example:", preds[0], "|", refs[0][0])