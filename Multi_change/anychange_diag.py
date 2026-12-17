"""Quick diagnosis: does AnyChange find any change on burned val tiles?"""
import numpy as np
from torchange.models.segment_any_change import AnyChange
from utils_tool.utils import load_images_anychange, create_binary_mask_anychange

DATA = "./data/BurnScar-Change-dataset/images"
CKPT = "./models_ckpt/sam_vit_h_4b8939.pth"

tiles = load_images_anychange(DATA, "val")
# first 8 tiles where at least 15% of pixels are burned
picked = [t for t in tiles if t[2].mean() >= 0.15][:8]
print(f"{len(picked)} burned tiles")



settings = [
    (60,  True, 0.8, 70),
    (100, True, 0.8, 70),
    (130, True, 0.8, 70),
    (155, True, 0.8, 70),
    (170, True, 0.8, 70),
]

for conf, bt, area, sim in settings:
    m = AnyChange("vit_h", sam_checkpoint=CKPT)
    m.make_mask_generator(points_per_side=16, stability_score_thresh=0.93)
    m.set_hyperparameters(
        change_confidence_threshold=conf,
        use_normalized_feature=True,
        bitemporal_match=bt,
        area_thresh=area,
        object_sim_thresh=sim,
    )
    n_masks, pred_frac, label_frac, ious = [], [], [], []
    for imgA, imgB, label, name in picked:
        changemasks, _, _ = m.forward(imgA, imgB)
        pred = create_binary_mask_anychange(changemasks)[0] > 0
        lab = label > 0
        n_masks.append(len(changemasks["rles"]))
        pred_frac.append(pred.mean())
        label_frac.append(lab.mean())
        ious.append((pred & lab).sum() / max((pred | lab).sum(), 1))
    print(f"conf={conf} bitemporal={bt}: masks/tile {np.mean(n_masks):.1f}, "
          f"predicted burned {np.mean(pred_frac):.3f} vs label {np.mean(label_frac):.3f}, "
          f"burned IoU {np.mean(ious):.3f}")