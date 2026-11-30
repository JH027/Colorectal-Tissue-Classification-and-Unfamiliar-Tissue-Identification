from pathlib import Path
from PIL import Image

JPEG_QUALITY = 75

def convert_folder(src, dst, quality=JPEG_QUALITY):
    for tif in Path(src).rglob("*.tif"):
        out = Path(dst) / tif.relative_to(src).with_suffix(".jpg")
        if out.exists():
            continue                      # lets you resume if interrupted
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.open(tif).convert("RGB").save(out, "JPEG", quality=quality)

convert_folder("../data/NCT-CRC-HE-100K", "../data/NCT-CRC-HE-100K-jpg")
convert_folder("../data/CRC-VAL-HE-7K",   "../data/CRC-VAL-HE-7K-jpg")