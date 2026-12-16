# ship-spotter

Upload a high-resolution satellite image and get a **box around each ship, with a shortlist of likely types to
check**: warship classes, carriers, landing ships, tankers, cargo and container ships, ferries, tugs, fishing vessels
and more (50 types).

**Try it in your browser:** [huggingface.co/spaces/Ghongha007/ship-spotter](https://huggingface.co/spaces/Ghongha007/ship-spotter).
The model runs in your browser tab; your image is not uploaded. It downloads the model (149 MB, once) from
[Ghongha007/ship-spotter-rtdetr](https://huggingface.co/Ghongha007/ship-spotter-rtdetr).

**It is a lead, not an identification.** It misses ships (especially small ones), sometimes boxes things that aren't
ships, confuses look-alike classes and only knows 50 types. Confirm every ship from its size, shape and deck layout,
and from other sources such as ship-tracking data and dated imagery.

**Also:** enter the image's resolution (metres per pixel) to get a rough length for each ship, and download the
results as a PNG with the boxes drawn on, a CSV or a JSON file. "Copy positions for osint-visuals" gives each ship's
position as percentages across and down the image, ready for the
[osint-visuals](https://github.com/Ghongha007/osint-visuals) graphics scripts (`--mark "X%,Y%,text"`).

## On the command line

The same model and the same tiling as the page, with what a browser tab can't do:

- **No size limit**, and every processor core: several times faster than the page (the Norfolk example: about 6 s, against about 30 s in the page).
- **Many images at once:** list them, or `--batch folder/`, with one `summary.csv` counting each type per image.
- **Changes between dates (`--compare`):** give images of the same place in date order, and it matches ships across them and lists which stayed, arrived or left (`changes.csv`, and `changes.geojson` for GeoTIFFs). A ship that moved counts as one leaving and one arriving, and a missed detection looks like a departure: check each one.
- **Extra passes (`--views 2` or `4`, `--scales`):** scans mirrored and upside-down copies, or other tile sizes, and says for each ship how many passes found it (`found_by`). Steady finds are found by every pass; doubtful ones by one. `--min-found 3` keeps only the steady ones.
- **GeoTIFFs**, as files or `https://` links such as Maxar's open data: reads only the area you ask for (`--bbox`), reads the resolution itself, and gives every ship map coordinates (GeoJSON boxes, for QGIS or Google Earth).

```
pip install "ship-spotter[geo] @ git+https://github.com/Ghongha007/ship-spotter"
ship-spotter image.jpg --mpp 0.5
ship-spotter --batch folder/ --mpp 0.5
ship-spotter day1.tif day2.tif day3.tif --compare
ship-spotter image.jpg --views 4 --min-found 3
ship-spotter https://.../visual.tif --bbox=-76.33,36.94,-76.31,36.96
```

Results go to `ship-spotter-out/`: for each image a `.png` with numbered boxes, `.csv` and `.json` (and `.geojson` for GeoTIFFs), plus `summary.csv`. `ship-spotter --help` lists every option. The model (149 MB) is downloaded once from Hugging Face and checked against its SHA-256; your images stay on your computer. `[geo]` adds rasterio for GeoTIFFs; without it, ordinary images work. Python 3.10 or later.

On the page's Norfolk example, one pass finds the same ships with the same boxes as the page, bar one: an Austin-class landing ship the page scores at 0.64 and one pass here scores below 0.2 (the two resize tiles slightly differently; the command resizes as in training). `--views 2` finds it, in every pass. Models like this are sensitive to small changes in the image; extra passes show which finds are steady.

## How well it works

RT-DETR (Apache-2.0) fine-tuned on [ShipRSImageNet V1.1](https://github.com/zzndream/ShipRSImageNet). On the
dataset's 687 held-back test images: **mAP@.5 0.78, COCO mAP 0.69, small ships 0.24** (8-bit ONNX model, as used in
the demo). Tested on a public-domain NAIP image of Naval Station Norfolk (June 2025, about 0.6 m per pixel): it found every large ship
and three of four tugs, but labelled the tugs "hovercraft" and missed most small boats in a marina. Full details in
the [model card](model/README.md).

Works best on sharp, top-down imagery at about 0.3 to 1 m per pixel. Large images are scanned in 930-px tiles.

## Files

- `index.html`, `app.js`, `detect.js` (tiles, decoding, merging), `labels.js`, `style.css`: the in-browser demo
  (classic scripts, ONNX Runtime Web 1.31.1).
- `model/`: model card, class names, input settings and test results. The ONNX file itself is on Hugging Face.
- `training/`: the Kaggle scripts (explore the dataset, train, export to ONNX and re-score).
- `examples/norfolk-2025-naip.jpg`: USDA NAIP, public domain, via Microsoft Planetary Computer.
- `ship_spotter/`: the command line (`config.py` this tool's model, labels and tiling; the rest is shared with the other spotter: `detect.py`, `images.py`, `model.py`, `align.py`, `cli.py`).
- `tests/`: `node tests/detect.test.js`; `python3 -m unittest tests/test_cli.py`; `tests/run.html` with `tests/serve.py` runs the real page on a local image.

## Licence

Code: MIT. Model weights: CC BY-NC-SA 4.0, **non-commercial**, because ShipRSImageNet is for academic use only. No
training images are included. Dataset: Zhang et al. (2021), "ShipRSImageNet: A Large-Scale Fine-Grained Dataset for
Ship Detection in High-Resolution Optical Remote Sensing Images," *IEEE JSTARS* 14, 8458–8472,
doi:[10.1109/JSTARS.2021.3104230](https://doi.org/10.1109/JSTARS.2021.3104230).

Made by [OSINT JOURNO](https://www.osintjourno.com). Follow [@osint_journo on Instagram](https://www.instagram.com/osint_journo/)
and [OSINT JOURNO on Substack](https://osintjourno.substack.com).
