# Step 2: look inside the uploaded dataset (no GPU, no internet needed; runs in under a minute)
# Add the dataset first: right panel -> "Add Input" -> search "shiprsimagenet-v11" (your private dataset) -> Add.
import os, json, collections

ROOT = "/kaggle/input"
print("Inputs attached:", os.listdir(ROOT))

# 1. Folder tree (3 levels), with file counts and a few example names
def tree(path, depth=0, max_depth=4):
    if depth > max_depth: return
    try: items = sorted(os.listdir(path))
    except Exception as e: print("  "*depth, "cannot list", path, e); return
    dirs = [i for i in items if os.path.isdir(os.path.join(path, i))]
    files = [i for i in items if not os.path.isdir(os.path.join(path, i))]
    print("  " * depth + os.path.basename(path) + f"/  [{len(files)} files]" + (f"  e.g. {files[:4]}" if files else ""))
    for d in dirs[:20]: tree(os.path.join(path, d), depth + 1, max_depth)
for d in os.listdir(ROOT): tree(os.path.join(ROOT, d))

# 2. Every JSON file: size and what is inside (COCO-style labels)
print("\nJSON label files:")
for root, _, files in os.walk(ROOT):
    for f in sorted(files):
        if f.lower().endswith(".json"):
            p = os.path.join(root, f)
            try:
                j = json.load(open(p))
                keys = list(j.keys()) if isinstance(j, dict) else type(j).__name__
                n_img = len(j.get("images", [])) if isinstance(j, dict) else "-"
                n_ann = len(j.get("annotations", [])) if isinstance(j, dict) else "-"
                cats = j.get("categories", []) if isinstance(j, dict) else []
                print(f"- {p.replace(ROOT,'')}: keys={keys}; images={n_img}; boxes={n_ann}; categories={len(cats)}")
                if cats: print("    first categories:", [c.get('name') for c in cats[:6]])
                if isinstance(j, dict) and j.get("images"): print("    first image entry:", j["images"][0])
                if isinstance(j, dict) and j.get("annotations"): print("    first box entry:", {k: j["annotations"][0][k] for k in list(j["annotations"][0])[:8]})
            except Exception as e:
                print(f"- {p}: could not read ({e})")

# 3. Split lists (train/val/test txt files), if present
print("\nSplit lists:")
for root, _, files in os.walk(ROOT):
    for f in sorted(files):
        if f.lower().endswith(".txt"):
            p = os.path.join(root, f)
            n = sum(1 for _ in open(p, errors="ignore"))
            print(f"- {p.replace(ROOT,'')}: {n} lines")

# 4. Image file types
ext = collections.Counter()
for root, _, files in os.walk(ROOT):
    for f in files: ext[os.path.splitext(f)[1].lower()] += 1
print("\nFile types:", dict(ext))
