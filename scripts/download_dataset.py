"""Download and unpack the Kleine Emme UAV gravel-bar dataset (Lang et al., 2021, HESS)."""

import shutil
import urllib.request
import zipfile
from pathlib import Path

DATA_URL = "https://github.com/1kaiser/GRAINet/releases/download/1/GRAINet_demo_data.zip"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw_dir = repo_root / "data" / "raw"
    proc_dir = repo_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / "GRAINet_demo_data.zip"
    target_npz = proc_dir / "data_KLEmme_1bank.npz"
    if target_npz.exists():
        print(f"Dataset already present at {target_npz} ({target_npz.stat().st_size:,} bytes)")
        return

    if not zip_path.exists():
        print(f"Downloading {DATA_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(DATA_URL, zip_path)

    print(f"Extracting data_KLEmme_1bank.npz -> {target_npz} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("data_KLEmme_1bank.npz"):
                with zf.open(member) as src, open(target_npz, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                break

    if not target_npz.exists():
        raise FileNotFoundError("data_KLEmme_1bank.npz not found inside downloaded archive.")
    print(f"Ready: {target_npz} ({target_npz.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
