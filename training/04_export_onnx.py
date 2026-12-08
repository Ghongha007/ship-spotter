# Step 4: convert the trained ship detector to ONNX (for the free in-browser demo) and check it is still accurate.
# Kaggle settings (right panel): Accelerator = NONE (CPU is enough, uses no GPU quota), Internet = ON.
# Inputs (Add Input):
#   1. the trained model: "Your Work" -> the training notebook (Version 2 output), or your saved "run-v2"
#      dataset. It must contain the folder best_model/ (config.json, model.safetensors, preprocessor_config.json).
#   2. your private dataset "shiprsimagenet-v11" (used only to re-score the converted model on the test split).
# Keep this notebook PRIVATE. Click "Save Version" -> "Save & Run All (Commit)". About 1 to 1.5 hours on CPU.
#
# Output (/kaggle/working/onnx/):
#   ship_detector_fp32.onnx  full-precision model (~170 MB)
#   ship_detector_int8.onnx  smaller model for the browser (MatMul layers quantised to 8-bit)
#   labels.json, demo_config.json, export_report.json (scores of all three versions on the same 687 test images)

QUICK = False            # True = check the conversion on 20 test images only (~5 min); False = full test split
INT8_OPS = ["MatMul", "Gemm"]   # quantise the transformer layers only; convolution layers stay full precision

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.44", "timm", "torchmetrics",
                "pycocotools", "onnx", "onnxruntime"], check=True)

import os, json, glob, time
import numpy as np, torch, onnx, onnxruntime as ort
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from torchmetrics.detection import MeanAveragePrecision
from onnxruntime.quantization import quantize_dynamic, QuantType

T0 = time.time()
OUT = "/kaggle/working/onnx"; os.makedirs(OUT, exist_ok=True)
FP32, INT8 = os.path.join(OUT, "ship_detector_fp32.onnx"), os.path.join(OUT, "ship_detector_int8.onnx")

# ---------- 1. find the model and the test split ----------
cfgs = glob.glob("/kaggle/input/**/best_model/config.json", recursive=True)
assert cfgs, "best_model/config.json not found: attach the training output (or the run-v2 dataset) as an input."
MODEL_DIR = os.path.dirname(cfgs[0]); print("Model:", MODEL_DIR)
coco = glob.glob("/kaggle/input/**/COCO_Format", recursive=True)
assert coco, "COCO_Format not found: attach the shiprsimagenet-v11 dataset as an input."
COCO, ROOT = coco[0], os.path.dirname(coco[0])
IMG_INDEX = {os.path.basename(p): p for p in glob.glob(os.path.join(ROOT, "**", "*.bmp"), recursive=True)}

processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = AutoModelForObjectDetection.from_pretrained(MODEL_DIR).eval()
id2label = {int(k): v for k, v in model.config.id2label.items()}
H_IN, W_IN = processor.size["height"], processor.size["width"]
print(f"{len(id2label)} classes, input {W_IN}x{H_IN}, {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

test_js = json.load(open(os.path.join(COCO, "ShipImageNet_test_bnbox_level_3.json")))
cats = sorted(test_js["categories"], key=lambda c: c["id"])
CAT2LBL = {c["id"]: i for i, c in enumerate(cats)}
assert [c["name"] for c in cats] == [id2label[i] for i in range(len(cats))], "class order differs from training"
gt_by_img = {}
for a in test_js["annotations"]:
    if a.get("ignore", 0) or a.get("iscrowd", 0): continue
    x, y, w, h = a["bbox"][:4]
    if w < 1 or h < 1: continue
    gt_by_img.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], CAT2LBL[a["category_id"]]))
images = test_js["images"][:20] if QUICK else test_js["images"]
print(f"test images: {len(images)}")

# ---------- 2. export to ONNX ----------
class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, pixel_values):
        o = self.m(pixel_values=pixel_values)
        return o.logits, o.pred_boxes

dummy = torch.zeros(1, 3, H_IN, W_IN)
kw = dict(input_names=["pixel_values"], output_names=["logits", "pred_boxes"], opset_version=17, do_constant_folding=True)
with torch.no_grad():
    try: torch.onnx.export(Wrap(model), (dummy,), FP32, dynamo=False, **kw)
    except TypeError: torch.onnx.export(Wrap(model), (dummy,), FP32, **kw)   # older torch has no dynamo argument
onnx.checker.check_model(FP32)
quantize_dynamic(FP32, INT8, weight_type=QuantType.QInt8, op_types_to_quantize=INT8_OPS)
size_mb = {k: os.path.getsize(p) / 1e6 for k, p in (("fp32", FP32), ("int8", INT8))}
print("ONNX sizes (MB):", {k: round(v, 1) for k, v in size_mb.items()}, f"| {time.time()-T0:.0f}s")

# ---------- 3. the same post-processing the browser demo will use ----------
def postprocess(logits, boxes, W, H, top=300):
    """logits [Q,C], boxes [Q,4] (cx,cy,w,h, 0-1) -> top detections in original pixels (x1,y1,x2,y2)."""
    scores = 1 / (1 + np.exp(-logits))                     # RT-DETR uses sigmoid scores, not softmax
    flat = scores.reshape(-1); idx = np.argsort(-flat)[:top]
    q, lbl = idx // scores.shape[1], idx % scores.shape[1]
    cx, cy, w, h = boxes[q].T
    xyxy = np.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1)
    return xyxy, flat[idx], lbl

sess = {k: ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for k, p in (("onnx_fp32", FP32), ("onnx_int8", INT8))}
metrics = {k: MeanAveragePrecision(box_format="xyxy", iou_type="bbox") for k in ("torch_fp32", "onnx_fp32", "onnx_int8")}
secs = {k: 0.0 for k in metrics}; max_diff = {"onnx_fp32": 0.0, "onnx_int8": 0.0}

# ---------- 4. score all three versions on the same test images ----------
for n, info in enumerate(images):
    img = Image.open(IMG_INDEX[info["file_name"]]).convert("RGB"); W, H = img.size
    px = processor(images=img, return_tensors="pt")["pixel_values"]
    g = gt_by_img.get(info["id"], [])
    target = [{"boxes": torch.tensor([b for b, _ in g], dtype=torch.float32).reshape(-1, 4),
               "labels": torch.tensor([l for _, l in g], dtype=torch.long)}]
    t = time.time()
    with torch.no_grad(): o = model(pixel_values=px)
    secs["torch_fp32"] += time.time() - t
    ref = (o.logits[0].numpy(), o.pred_boxes[0].numpy())
    outs = {"torch_fp32": ref}
    for k, s in sess.items():
        t = time.time(); lg, bx = s.run(None, {"pixel_values": px.numpy()}); secs[k] += time.time() - t
        outs[k] = (lg[0], bx[0])
        max_diff[k] = max(max_diff[k], float(np.abs(1 / (1 + np.exp(-lg[0])) - 1 / (1 + np.exp(-ref[0]))).max()))
    for k, (lg, bx) in outs.items():
        b, sc, lb = postprocess(lg, bx, W, H)
        metrics[k].update([{"boxes": torch.tensor(b, dtype=torch.float32), "scores": torch.tensor(sc, dtype=torch.float32),
                            "labels": torch.tensor(lb, dtype=torch.long)}], target)
    if n % 50 == 0: print(f"{n}/{len(images)} images | {time.time()-T0:.0f}s", flush=True)

# ---------- 5. report ----------
report = {"test_images": len(images), "quick_check": QUICK, "input_size": [H_IN, W_IN], "opset": 17,
          "int8_ops": INT8_OPS, "size_mb": size_mb, "max_score_diff_vs_torch": max_diff, "versions": {}}
for k, m in metrics.items():
    r = m.compute()
    report["versions"][k] = {"mAP": float(r["map"]), "mAP50": float(r["map_50"]), "mAP_small": float(r["map_small"]),
                             "cpu_sec_per_image": secs[k] / len(images)}
report["note"] = ("COCO-style mAP@[.5:.95] on the official ShipRSImageNet V1.1 test split, level 3 (50 classes). "
                  "torch_fp32 runs in full precision on CPU, so it can differ slightly from the GPU mixed-precision "
                  "score in results.json.")
json.dump(report, open(os.path.join(OUT, "export_report.json"), "w"), indent=1)
json.dump({str(k): v for k, v in id2label.items()}, open(os.path.join(OUT, "labels.json"), "w"), indent=1)
pp = processor.to_dict()
json.dump({"input_name": "pixel_values", "outputs": ["logits", "pred_boxes"], "input_size": [H_IN, W_IN],
           "resize": "stretch to input_size (no padding)", "rescale_factor": pp.get("rescale_factor", 1 / 255),
           "do_normalize": bool(pp.get("do_normalize", False)), "image_mean": pp.get("image_mean"),
           "image_std": pp.get("image_std"), "channel_order": "RGB, NCHW", "scores": "sigmoid(logits)",
           "boxes": "pred_boxes = (cx, cy, w, h) as fractions of the image"},
          open(os.path.join(OUT, "demo_config.json"), "w"), indent=1)
print("EXPORT REPORT:", json.dumps(report, indent=1))
print(f"Done in {(time.time()-T0)/60:.0f} min.")
