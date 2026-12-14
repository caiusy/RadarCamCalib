"""Opt-in downloader for the official eight-frame UTIAS ASRL Boreas example.

Data license: CC BY 4.0, Attribution: University of Toronto ASRL.
This command never uploads files; run outside the Git checkout.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
import argparse
import hashlib
import time

BASE = "https://boreas.s3.amazonaws.com/boreas-2021-09-02-11-42/"
MAX_BYTES = 5_000_000
FILES = {
    "camera/1630597471028861.png": "e3f9ffeebd5da89ebee6b37b0854960de54070d716a70becb3f7e2a65cdd7329",
    "camera/1630597471328924.png": "79cd976776d3c94b5a08fb8f7fa168bb7d3e8432c9e3c7f4f33c1049b80d2de6",
    "camera/1630597471528963.png": "96242f8e2a22c245e2f7733bf74deb6a28627d9ecb74f0a5a483e681ccac20f2",
    "camera/1630597471828972.png": "17044b24ed3c7e556db23cee1e3b7056d92f6757a2bbc378872ca785aa718144",
    "camera/1630597472028974.png": "c7dbc0ec6cb081fed03b18cb48d77b2398bd10a3bcb481a1da3b721d94f4c2ee",
    "camera/1630597472328977.png": "c3770abfa3e8ca39b2499421190bc5f0bd7f9b78fcb85af61f01d85afc131ca5",
    "camera/1630597472528988.png": "56ad907d882e8a55b8cda5ebfde2b8faee2272befc84c7a21e53e5f420409629",
    "camera/1630597472828990.png": "34c92a3abcd69c2cd08de4bf2c80ba9999704e6f800a5987dcd57cd2e46ba48d",
    "radar/1630597471057473.png": "d0dbc3f6b17be6a9be86643e5a951cd26ceffdb01a13c3393b945820bd6bc6b7",
    "radar/1630597471308092.png": "3cd195e5a3f1e7ee16a7b68d952c43a18a397092049d6d487728dd6b11316678",
    "radar/1630597471558089.png": "9363adbe2d3edda7c6ba2b2850113f60eb01c59c29110422a0266c009595df30",
    "radar/1630597471808090.png": "efbbfb2ec97fb9e93fb38e338a52bd79e150fafe43e97e52f30be4b0b4c54f55",
    "radar/1630597472058090.png": "b837b37b4bee56db0cecc57a4120d1f1031ee425d3571204d3f4b0f35e347e23",
    "radar/1630597472307461.png": "d7d67dd08289c6fb28c7d9250670e5e6808a7528b95d84f29ffd1e6e11964c71",
    "radar/1630597472556833.png": "c8c5010a412f7945234831e14278e6ad1036dc8340c7d03dfc9ee99fc71e5983",
    "radar/1630597472806831.png": "95c4cee59db78d9c9023bec47298763f0855e59a95b4de5b4b17f0ced5bba040",
    "calib/P_camera.txt": "1d17385929583172e63ed65b190bc9771b047ab96f8579750dab084cce24f975",
    "calib/T_camera_lidar.txt": "6e6451f9dfabc42b1bb65e437d890a471412c62b12ad9dc995bf16b36b605bdc",
    "calib/T_radar_lidar.txt": "ab2f6cf96814af97178fc7a44b04d67625397467e782cb3143e1af5f174b88e4",
}


def fetch_one(raw, item):
    key, expected = item
    target = raw / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            return
        raise ValueError(f"Existing file differs: {key}")
    for attempt in range(3):
        try:
            with urlopen(BASE + key, timeout=20) as response:
                body = response.read(MAX_BYTES + 1)
            break
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"Could not fetch official Boreas object {key}; retry to reuse verified files") from error
            time.sleep(attempt + 1)
    if len(body) > MAX_BYTES or hashlib.sha256(body).hexdigest() != expected:
        raise ValueError(f"Official object failed size or integrity check: {key}")
    with target.open("xb") as f:
        f.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local staging directory outside the checkout")
    args = parser.parse_args()
    root = args.directory.expanduser().resolve()
    if any((parent / ".git").is_file() or (parent / ".git" / "HEAD").is_file()
           for parent in (root, *root.parents)):
        parser.error("Place public sample data outside any Git checkout")
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: fetch_one(raw, item), FILES.items()))
    print(f"Verified {len(FILES)} official objects by SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
