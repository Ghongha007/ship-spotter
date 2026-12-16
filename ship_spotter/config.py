"""ship-spotter's own settings for the command line: the model, its labels and how the page tiles images. The rest
of the package is shared with plane-spotter's command line."""
NAME = "ship-spotter"
URL = "https://huggingface.co/Ghongha007/ship-spotter-rtdetr/resolve/main/ship_detector_int8.onnx"
SHA256 = "9aeb60e318d181cc3efb89fb91c49e57e1bf5b99cc97ab2fdac612dc473336fe"
BYTES = 149098610
LICENCE = "CC BY-NC-SA 4.0 (non-commercial use only); trained on ShipRSImageNet"
SIZE = 800                    # the model's input: tiles are stretched to 800 x 800 (as in training)
TILE, OVERLAP = 930, 150      # ShipRSImageNet's xView images were cut into 930 px tiles with 150 px overlap
MERGE_CONTAINED = 0           # duplicates merged by overlap only, as the page does
SIZE_FIELD = "length_m"
MATCH_M = 20                  # --compare: the same ship if within 20 m (or half its length)
NOTE = ("AI model leads, not identifications. Confirm every ship from its size, shape and other sources. Lengths are "
        "rough, from the box and the resolution.")
PNG_FOOTER = "Boxes: ship-spotter by OSINT JOURNO. AI model leads, not identifications. Numbers match the results list."
DESCRIPTION = ("Find ships in high-resolution satellite or aerial images and suggest likely types (out of 50) to check. "
               "Types, never named ships: a lead to check, not an identification.")
EPILOG = ("Examples:\n"
          "  ship-spotter port.jpg --mpp 0.5\n"
          "  ship-spotter --batch folder/                        every image in a folder, with summary.csv\n"
          "  ship-spotter day1.tif day2.tif day3.tif --compare   which ships arrived, left or stayed\n"
          "  ship-spotter port.jpg --views 4 --min-found 2       extra passes; keep ships found at least twice\n"
          "  ship-spotter https://.../visual.tif --bbox=-76.33,36.94,-76.31,36.96\n"
          "Model: CC BY-NC-SA 4.0, non-commercial use only. Images stay on this computer.")
MPP_HELP = "metres per pixel, for ship lengths (read from GeoTIFFs automatically)"

LABELS = [
    dict(n="Ship", general="ship"), dict(n="Warship", general="warship"), dict(n="Submarine"),
    dict(n="Aircraft carrier", general="aircraft carrier"), dict(n="Enterprise"), dict(n="Nimitz"), dict(n="Midway"),
    dict(n="Ticonderoga"), dict(n="Destroyer", general="destroyer"), dict(n="Atago DD"), dict(n="Arleigh Burke DD"),
    dict(n="Hatsuyuki DD"), dict(n="Hyuga DD"), dict(n="Asagiri DD"), dict(n="Frigate", general="frigate"),
    dict(n="Perry FF"), dict(n="Patrol"), dict(n="Landing", general="landing ship"), dict(n="YuTing LL"),
    dict(n="YuDeng LL"), dict(n="YuDao LL"), dict(n="YuZhao LL"), dict(n="Austin LL"), dict(n="Osumi LL"),
    dict(n="Wasp LL"), dict(n="LSD_41 LL"), dict(n="LHA LL"), dict(n="Commander"),
    dict(n="Auxiliary Ships", general="auxiliary ship"), dict(n="Medical ship"), dict(n="Test ship"),
    dict(n="Training ship"), dict(n="AOE"), dict(n="Masyuu AS"), dict(n="Sanantonio AS"), dict(n="EPF"),
    dict(n="Merchant", general="merchant ship"), dict(n="Container Ship"), dict(n="RoRo"), dict(n="Cargo"),
    dict(n="Barge"), dict(n="Tugboat"), dict(n="Ferry"), dict(n="Yacht"), dict(n="Sailboat"), dict(n="Fishing Vessel"),
    dict(n="Oil Tanker"), dict(n="Hovercraft"), dict(n="Motorboat"), dict(n="DOCK", dock=True),
]


def name(c):
    L = LABELS[c]
    return f"{L['general']}, exact type unclear" if L.get("general") else "dock (not a ship)" if L.get("dock") else L["n"]


def colour(c):
    return (0x94, 0xA3, 0xB8) if LABELS[c].get("dock") else (0xFB, 0xBF, 0x24)


def tile_for(mpp):
    return TILE   # the page always uses 930 px tiles; --scales changes this


def tiles(W, H, size=TILE):
    """Tiles of side size covering a W x H image, as the page does. Small images are one tile."""
    if W <= size * 1.2 and H <= size * 1.2:
        return [dict(x=0, y=0, w=W, h=H)]
    step = size - round(size * OVERLAP / TILE)
    def axis(N):
        out, p = [], 0
        while True:
            if p + size >= N:
                out.append(max(0, N - size))
                return out
            out.append(p)
            p += step
    return [dict(x=x, y=y, w=min(size, W), h=min(size, H)) for y in axis(H) for x in axis(W)]


def keep(d, args):
    return args.docks or not LABELS[d["top"][0][0]].get("dock")


def extra_fields(d, r):
    return {}


def add_options(ap):
    ap.add_argument("--docks", action="store_true", help="also list docks (the model's 'dock' class, not a ship)")


def summary(res):
    top = ", ".join(f"{n} {t}" for t, n in list(res["by_type"].items())[:4])
    return (f"{res['found']} possible ship{'s' if res['found'] != 1 else ''}" + (f" ({top}{', ...' if len(res['by_type']) > 4 else ''})" if top else "")
            + f"; {res['seconds']} s")

EXAMPLE_MPP, EXAMPLE_MIN = 0.6, 10      # tests: 10 ships in one pass; the page finds 11 (an Austin-class at 0.64 that one pass here scores under 0.2; --views 2 finds it)
