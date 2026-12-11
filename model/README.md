---
license: cc-by-nc-sa-4.0
library_name: onnx
pipeline_tag: object-detection
base_model: PekingU/rtdetr_r50vd
tags:
- object-detection
- remote-sensing
- satellite-imagery
- ships
- osint
- rt-detr
- onnx
---

# ship-spotter-rtdetr

An object detector that finds ships in high-resolution optical satellite images and suggests a type for each from 50
classes (warship classes, carriers, landing ships, tankers, cargo and container ships, ferries, tugs, fishing vessels
and more). It is RT-DETR (`PekingU/rtdetr_r50vd`, Apache-2.0) fine-tuned by [OSINT JOURNO](https://huggingface.co/OSINT-JOURNO)
on [ShipRSImageNet V1.1](https://github.com/zzndream/ShipRSImageNet), exported to ONNX with the transformer layers
quantised to 8 bits.

**Try it in your browser:** [huggingface.co/spaces/Ghongha007/ship-spotter](https://huggingface.co/spaces/Ghongha007/ship-spotter)
(the model runs in the visitor's browser; images are not uploaded). Code and training scripts:
[github.com/Ghongha007/ship-spotter](https://github.com/Ghongha007/ship-spotter).

## Results

COCO-style evaluation on the official ShipRSImageNet V1.1 test split (687 images), level 3 (50 classes):

| Version | mAP@[.5:.95] | mAP@.5 | mAP small | CPU s/image | Size |
|---|---|---|---|---|---|
| ONNX fp32 (not published here) | 0.694 | 0.778 | 0.233 | 1.80 | 172 MB |
| **ONNX int8 (`ship_detector_int8.onnx`)** | **0.688** | **0.779** | **0.240** | 1.58 | 149 MB |

Best validation mAP during training: 0.677. Small ships are the weak spot. On a public-domain NAIP image of Naval
Station Norfolk (June 2025, about 0.6 m per pixel) the model found every large ship and three of four tugs, but labelled the tugs
"Hovercraft" and missed most small boats in a marina.

## Input and output

- Input `pixel_values`: float32 `[1, 3, 800, 800]`, RGB, the image (or a 930-px tile of a larger image) stretched to
  800 × 800 without padding, values divided by 255, no mean/std normalisation. See `demo_config.json`.
- Outputs `logits` `[1, 300, 50]` (apply a sigmoid per class) and `pred_boxes` `[1, 300, 4]` (centre x, centre y,
  width, height as fractions of the input). Class names in output order: `labels.json`.
- Works best on top-down imagery at about 0.3 to 1 m per pixel. Larger images: cut into 930-px tiles with 150-px
  overlap (as the dataset did for xView) and merge duplicate boxes.

Eight classes are catch-alls the dataset's labellers used when the exact type was unclear (Ship, Warship, Aircraft
carrier, Destroyer, Frigate, Landing, Auxiliary Ships, Merchant). `DOCK` is infrastructure, not a ship.

## Training

72 epochs on Kaggle (2 × T4, about 7.8 hours), 800 px input, batch 4, AdamW (learning rate 1e-4, backbone 1e-5, weight decay 1e-4, 500-step warm-up then cosine decay),
horizontal and vertical flips, mixed precision; the checkpoint with the best validation mAP (evaluated every 4 epochs)
was kept. Splits as published: 2,198 train, 550 validation, 687 test images. The scripts are in the GitHub repository.

## Intended use and limits

A lead for open-source researchers and journalists: where the ships are in an image and which types to check. It is
not an identification. It misses ships, produces false boxes, confuses look-alike classes and only knows 50 types.
Confirm every ship from its dimensions, deck layout and other sources (ship-tracking data, dated imagery, official
releases). The training data is mostly ports and naval bases in optical imagery; open sea, clouds, oblique views,
radar (SAR) and lower resolutions will work worse. Do not use it as the basis for any decision that could harm people.

## Licence and credit

The weights are released under **CC BY-NC-SA 4.0 (non-commercial)**, because the training data is for academic,
non-commercial use only. ShipRSImageNet's README states: "All images and their associated annotations in
ShipRSImageNet can be used for academic purposes only, but any commercial use is prohibited." Its images come from
xView, HRSC2016, FGSD, the Airbus Ship Detection Challenge and Chinese satellites (GaoFen-2, JiLin-1), whose own terms
also apply. No training images are redistributed here. The base model, RT-DETR, is Apache-2.0.

If you use this model, please cite the dataset:

> Z. Zhang, L. Zhang, Y. Wang, P. Feng and R. He, "ShipRSImageNet: A Large-Scale Fine-Grained Dataset for Ship
> Detection in High-Resolution Optical Remote Sensing Images," *IEEE Journal of Selected Topics in Applied Earth
> Observations and Remote Sensing*, vol. 14, pp. 8458–8472, 2021, doi:10.1109/JSTARS.2021.3104230.

Made by [OSINT JOURNO](https://huggingface.co/OSINT-JOURNO).
