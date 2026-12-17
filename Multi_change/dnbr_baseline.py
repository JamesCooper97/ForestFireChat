"""dNBR threshold baseline for BurnScar-Change.

The threshold is chosen on the validation split (maximising mIoU) and then
applied once to the test split. Run from the Multi_change folder:

    python dnbr_baseline.py
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--images", default="./data/BurnScar-Change-dataset/images")
parser.add_argument("--lists", default="./data/BurnScar-Change")
parser.add_argument("--stretch", default="./data/BurnScar-Change-dataset/stretch_stats.json")
args = parser.parse_args()

BINS = np.linspace(-2.0, 2.0, 4001)   # dNBR histogram bins, width 0.001

with open(args.stretch) as fh:
    st = json.load(fh)["s2"]
LOW = np.array(st["low"], np.float32)    # order: B12, B8, B4
HIGH = np.array(st["high"], np.float32)


def read_list(split):
    with open(os.path.join(args.lists, f"{split}.txt")) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def nbr(png):
    """NBR = (B8 - B12) / (B8 + B12), from the stretched 8-bit PNG.

    Channels are R = B12, G = B8, B = B4. The stretch is linear and the same
    for pre and post images, so it is inverted back to reflectance values.
    Returns NBR and a no-data mask (all three channels 0).
    """
    px = png.astype(np.float32)
    nodata = np.all(png == 0, axis=2)
    refl = LOW + px / 255.0 * (HIGH - LOW)
    b12, b8 = refl[..., 0], refl[..., 1]
    return (b8 - b12) / np.maximum(b8 + b12, 1e-6), nodata


def dnbr_and_label(split, name):
    a = np.array(Image.open(os.path.join(args.images, split, "A", name)).convert("RGB"))
    b = np.array(Image.open(os.path.join(args.images, split, "B", name)).convert("RGB"))
    lab = np.array(Image.open(os.path.join(args.images, split, "label", name))) > 0
    nbr_pre, bad_a = nbr(a)
    nbr_post, bad_b = nbr(b)
    d = nbr_pre - nbr_post
    d[bad_a | bad_b] = -9.0           # no-data is always predicted unburned
    return d, lab


def histograms(split):
    hb = np.zeros(len(BINS) + 1, np.int64)   # burned pixels
    hu = np.zeros(len(BINS) + 1, np.int64)   # unburned pixels
    for name in read_list(split):
        d, lab = dnbr_and_label(split, name)
        idx = np.digitize(d, BINS)
        hb += np.bincount(idx[lab], minlength=len(BINS) + 1)
        hu += np.bincount(idx[~lab], minlength=len(BINS) + 1)
    return hb, hu


def scores_from_counts(tp, fp, fn, tn):
    iou_b = tp / max(tp + fp + fn, 1)
    iou_u = tn / max(tn + fp + fn, 1)
    return iou_u, iou_b, (iou_u + iou_b) / 2


def scores_at(hb, hu, threshold):
    """Predict burned where dNBR >= threshold, using the histograms."""
    k = np.searchsorted(BINS, threshold) + 1          # first bin index >= threshold
    tp = hb[k:].sum()
    fn = hb[:k].sum()
    fp = hu[k:].sum()
    tn = hu[:k].sum()
    return scores_from_counts(tp, fp, fn, tn)


print("Reading validation tiles...")
hb_val, hu_val = histograms("val")
thresholds = np.round(np.arange(-0.2, 1.0, 0.005), 3)
val_miou = [scores_at(hb_val, hu_val, t)[2] for t in thresholds]
best = float(thresholds[int(np.argmax(val_miou))])
print(f"Best validation threshold: dNBR >= {best:.3f}  (val mIoU {max(val_miou):.4f})")

print("Reading test tiles...")
hb_test, hu_test = histograms("test")
for label, t in [("Tuned on val", best), ("USGS low severity", 0.10), ("USGS moderate-low", 0.27)]:
    iou_u, iou_b, miou = scores_at(hb_test, hu_test, t)
    print(f"{label:20s} threshold {t:.3f}   IoU unburned {iou_u:.4f}   "
          f"IoU burned {iou_b:.4f}   mIoU {miou:.4f}")