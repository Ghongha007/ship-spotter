# Step 3: train an RT-DETR ship detector on ShipRSImageNet V1.1 (level 3: 50 ship types)
# Kaggle settings (right panel): Accelerator = GPU (T4 or P100), Internet = ON,
# Input = your private dataset "shiprsimagenet-v11". Keep the notebook PRIVATE (academic-use data).
#
# FIRST do a quick test: leave DRY_RUN = True, click "Run All" (about 5 minutes). If it ends with
# "DRY RUN OK", set DRY_RUN = False and click "Save Version" -> "Save & Run All (Commit)".
# The full run trains in the background (you can close the tab) and stops itself before Kaggle's 12-hour limit.
# To continue a stopped run: attach this notebook's previous output as an input ("Add Input" -> "Your Work"
# -> this notebook) and commit again; it resumes from the last checkpoint.
#
# Model: RT-DETR (Apache-2.0) via Hugging Face transformers. Images stay on Kaggle; only the model is published later.

DRY_RUN = True           # True = 5-minute test on a few images; False = full training
LEVEL = 3                # label level: 0 (ship/dock) ... 3 (50 types)
CHECKPOINT = "PekingU/rtdetr_r50vd"   # pretrained RT-DETR, Apache-2.0
IMG_SIZE = 800           # training resolution (images are ~930 px); ships can be small
BATCH = 4
EPOCHS = 72
LR, LR_BACKBONE = 1e-4, 1e-5
EVAL_EVERY = 4           # evaluate on the validation split every N epochs
TIME_LIMIT_H = 11.0      # stop safely before Kaggle's 12 h limit
SEED = 42

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44", "timm", "torchmetrics", "pycocotools"], check=True)

import os, json, glob, math, time, random
import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from torchmetrics.detection import MeanAveragePrecision

T0 = time.time()
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
assert DEV == "cuda" or DRY_RUN, "Turn on the GPU accelerator in the right panel."
OUT = "/kaggle/working"; CK = os.path.join(OUT, "ckpt"); os.makedirs(CK, exist_ok=True)

# ---------- 1. find the dataset ----------
coco_dirs = [p for p in glob.glob("/kaggle/input/**/COCO_Format", recursive=True)]
assert coco_dirs, "COCO_Format folder not found: is the dataset attached as an input?"
COCO = coco_dirs[0]; ROOT = os.path.dirname(COCO)
print("Dataset root:", ROOT)
def ann_file(split): 
    p = os.path.join(COCO, f"ShipImageNet_{split}_bnbox_level_{LEVEL}.json")
    assert os.path.exists(p), p
    return p
# index every .bmp image by file name (the JSON only stores names)
IMG_INDEX = {}
for p in glob.glob(os.path.join(ROOT, "**", "*.bmp"), recursive=True):
    IMG_INDEX[os.path.basename(p)] = p
print("Images indexed:", len(IMG_INDEX))

train_js = json.load(open(ann_file("train")))
cats = sorted(train_js["categories"], key=lambda c: c["id"])
CAT2LBL = {c["id"]: i for i, c in enumerate(cats)}
id2label = {i: c["name"] for i, c in enumerate(cats)}
label2id = {v: k for k, v in id2label.items()}
print(f"Level {LEVEL}: {len(cats)} classes, e.g. {list(id2label.values())[:8]}")

# ---------- 2. dataset ----------
class ShipDS(Dataset):
    def __init__(self, js, processor, train=False, limit=None):
        self.p, self.train = processor, train
        self.imgs = js["images"][:limit] if limit else js["images"]
        self.by_img = {}
        for a in js["annotations"]:
            if a.get("ignore", 0) or a.get("iscrowd", 0): continue
            x, y, w, h = a["bbox"][:4]
            if w < 1 or h < 1: continue
            self.by_img.setdefault(a["image_id"], []).append((x, y, w, h, CAT2LBL[a["category_id"]]))
        missing = [i["file_name"] for i in self.imgs if i["file_name"] not in IMG_INDEX]
        assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
    def __len__(self): return len(self.imgs)
    def __getitem__(self, k):
        info = self.imgs[k]
        img = Image.open(IMG_INDEX[info["file_name"]]).convert("RGB")
        W, H = img.size
        boxes = [list(b) for b in self.by_img.get(info["id"], [])]
        if self.train:                      # satellite views have no "up": flip both ways
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                for b in boxes: b[0] = W - b[0] - b[2]
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                for b in boxes: b[1] = H - b[1] - b[3]
        anns = [{"bbox": b[:4], "category_id": b[4], "area": b[2] * b[3], "iscrowd": 0} for b in boxes]
        enc = self.p(images=img, annotations={"image_id": info["id"], "annotations": anns}, return_tensors="pt")
        gt = torch.tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        gl = torch.tensor([b[4] for b in boxes], dtype=torch.long)
        return enc["pixel_values"][0], enc["labels"][0], {"boxes": gt, "labels": gl, "size": (H, W)}

def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch]

processor = AutoImageProcessor.from_pretrained(CHECKPOINT, size={"height": IMG_SIZE, "width": IMG_SIZE})
lim = 16 if DRY_RUN else None
ds_tr = ShipDS(train_js, processor, train=True, limit=lim)
ds_va = ShipDS(json.load(open(ann_file("val"))), processor, limit=lim)
ds_te = ShipDS(json.load(open(ann_file("test"))), processor, limit=lim)
print(f"train {len(ds_tr)} | val {len(ds_va)} | test {len(ds_te)} images")
dl_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
dl_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False, num_workers=2, collate_fn=collate)
dl_te = DataLoader(ds_te, batch_size=BATCH, shuffle=False, num_workers=2, collate_fn=collate)

# ---------- 3. model, optimiser, resume ----------
model = AutoModelForObjectDetection.from_pretrained(CHECKPOINT, id2label=id2label, label2id=label2id,
                                                    ignore_mismatched_sizes=True).to(DEV)
bb = [p for n, p in model.named_parameters() if "backbone" in n]
rest = [p for n, p in model.named_parameters() if "backbone" not in n]
opt = torch.optim.AdamW([{"params": rest, "lr": LR}, {"params": bb, "lr": LR_BACKBONE}], weight_decay=1e-4)
epochs = 1 if DRY_RUN else EPOCHS
steps_total = epochs * max(1, len(dl_tr))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
start_epoch, best_map, history = 0, -1.0, []
prev = sorted(glob.glob("/kaggle/input/**/ckpt/last.pt", recursive=True)) + ([os.path.join(CK, "last.pt")] if os.path.exists(os.path.join(CK, "last.pt")) else [])
if prev and not DRY_RUN:
    st = torch.load(prev[-1], map_location=DEV, weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    start_epoch, best_map, history = st["epoch"] + 1, st["best_map"], st["history"]
    print(f"Resumed from {prev[-1]} at epoch {start_epoch} (best val mAP {best_map:.3f})")
    for f in ("best.pt",):           # carry the best model over from the previous run
        src = os.path.join(os.path.dirname(prev[-1]), f)
        if os.path.exists(src) and src != os.path.join(CK, f): os.system(f"cp '{src}' '{CK}/{f}'")

# ---------- 4. evaluation ----------
@torch.no_grad()
def evaluate(dl):
    model.eval(); m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=False)
    for px, _, gts in dl:
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            out = model(pixel_values=px.to(DEV))
        res = processor.post_process_object_detection(out, threshold=0.0, target_sizes=[g["size"] for g in gts])
        m.update([{"boxes": r["boxes"].float().cpu(), "scores": r["scores"].float().cpu(), "labels": r["labels"].cpu()} for r in res],
                 [{"boxes": g["boxes"], "labels": g["labels"]} for g in gts])
    r = m.compute(); model.train()
    return {"mAP": float(r["map"]), "mAP50": float(r["map_50"]), "mAP_small": float(r["map_small"])}

def save(name, epoch):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "epoch": epoch, "best_map": best_map, "history": history}, os.path.join(CK, name))

# ---------- 5. train ----------
model.train(); stopped_early = False
for ep in range(start_epoch, epochs):
    t_ep, tot = time.time(), 0.0
    for i, (px, labels, _) in enumerate(dl_tr):
        labels = [{k: v.to(DEV) for k, v in l.items()} for l in labels]
        with torch.autocast(device_type="cuda", enabled=(DEV == "cuda")):
            loss = model(pixel_values=px.to(DEV), labels=labels).loss
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        if DRY_RUN and i >= 3: break
    rec = {"epoch": ep, "loss": tot / max(1, i + 1), "min": (time.time() - t_ep) / 60}
    if DRY_RUN or (ep + 1) % EVAL_EVERY == 0 or ep == epochs - 1:
        rec.update(evaluate(dl_va))
        if rec["mAP"] > best_map:
            best_map = rec["mAP"]; save("best.pt", ep); model.save_pretrained(os.path.join(OUT, "best_model")); processor.save_pretrained(os.path.join(OUT, "best_model"))
    history.append(rec); save("last.pt", ep); print(rec, flush=True)
    json.dump(history, open(os.path.join(OUT, "history.json"), "w"), indent=1)
    hours = (time.time() - T0) / 3600
    if hours + 1.3 * rec["min"] / 60 > TIME_LIMIT_H:
        print(f"Stopping at epoch {ep} to stay inside the time limit ({hours:.1f} h). Attach this output and commit again to resume.")
        stopped_early = True; break

# ---------- 6. final test (held-back split, run once at the very end) ----------
if not stopped_early:
    if os.path.exists(os.path.join(CK, "best.pt")):
        model.load_state_dict(torch.load(os.path.join(CK, "best.pt"), map_location=DEV, weights_only=False)["model"])
    test = evaluate(dl_te)
    summary = {"level": LEVEL, "classes": len(cats), "checkpoint": CHECKPOINT, "img_size": IMG_SIZE,
               "epochs_trained": len(history), "best_val_mAP": best_map, "test": test,
               "note": "COCO-style mAP@[.5:.95] on the official ShipRSImageNet V1.1 test split (687 images)."}
    json.dump(summary, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("TEST RESULTS:", json.dumps(summary, indent=1))
print("DRY RUN OK: set DRY_RUN = False and commit." if DRY_RUN else "Training finished.")
