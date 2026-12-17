from torchange.models.segment_any_change import AnyChange
from utils_tool.utils import load_images_anychange

DATA = "./data/BurnScar-Change-dataset/images"
CKPT = "./models_ckpt/sam_vit_h_4b8939.pth"

tiles = load_images_anychange(DATA, "val")
picked = [t for t in tiles if t[2].mean() >= 0.15][:40]

m = AnyChange("vit_h", sam_checkpoint=CKPT)
m.make_mask_generator(points_per_side=16, stability_score_thresh=0.93)
m.set_hyperparameters(
    change_confidence_threshold=155,
    use_normalized_feature=True,
    bitemporal_match=True,
    area_thresh=0.8,
    object_sim_thresh=70,
)
counts = []
for imgA, imgB, label, name in picked:
    changemasks, _, _ = m.forward(imgA, imgB)
    counts.append(len(changemasks["rles"]))
print("masks per tile, one reused model:", counts)