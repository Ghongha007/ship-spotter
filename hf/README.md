---
title: ship-spotter
emoji: 🚢
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Find ships in satellite images, with likely types to check
tags:
- osint
- satellite-imagery
- ships
- object-detection
- journalism
models:
- Ghongha007/ship-spotter-rtdetr
---

# ship-spotter

Upload a high-resolution satellite image and get a box around each ship, with a shortlist of likely types to check
(50 types). It is a lead, not an identification: confirm every ship yourself.

The model runs in your browser and your image is not uploaded. Model, accuracy and licence (non-commercial):
[Ghongha007/ship-spotter-rtdetr](https://huggingface.co/Ghongha007/ship-spotter-rtdetr). Code:
[github.com/Ghongha007/ship-spotter](https://github.com/Ghongha007/ship-spotter) (MIT). Made by
[OSINT JOURNO](https://huggingface.co/OSINT-JOURNO).
