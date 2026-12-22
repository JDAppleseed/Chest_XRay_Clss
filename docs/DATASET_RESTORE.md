# Restoring NIH ChestX-ray14

The full [NIH Chest X-rays dataset on Kaggle](https://www.kaggle.com/nih-chest-xrays/data) is excluded from Git. The original local download used version 3 of `nih-chest-xrays/data`. Full training and evaluation require the images. A small local sample alone cannot satisfy the full manifests.

## Restore the same version

Run from the repository root with the project environment activated and KaggleHub installed. Allow about 46 GB for the extracted dataset plus temporary space for the archive. Sign in to Kaggle if prompted. This procedure downloads to a new directory to avoid stale completion markers and preserve local metadata. If the original dataset directory is missing, it installs the complete download. Otherwise it restores just the 12 missing image folders.

```bash
python - <<'PY'
from pathlib import Path
import kagglehub

root = Path("data/raw/nih_chestxray14_full").resolve()
stage = root.with_name(root.name + "_restore")
folders = [f"images_{i:03d}" for i in range(1, 13)]
if stage.exists() or any((root / name).exists() for name in folders):
    raise SystemExit("Check the existing restore directory or image folders before retrying.")
root.parent.mkdir(parents=True, exist_ok=True)
kagglehub.dataset_download("nih-chest-xrays/data/versions/3", output_dir=str(stage))
if not all((stage / name / "images").is_dir() for name in folders):
    raise SystemExit("Check the downloaded directory layout before continuing.")
if not root.exists():
    stage.rename(root)
else:
    for name in folders:
        (stage / name).rename(root / name)
    print("Compare the remaining metadata with the original files before removing", stage)
PY
```

For the latest release, [the existing downloader](../scripts/download_runpod_dataset.py) also supports a fresh, empty local destination with `--workspace-root "$PWD" --output-dir "$PWD/data/raw/nih_chestxray14_latest"`. A stale KaggleHub bundle.complete marker can make a partial dataset appear complete.

## Verify before starting a full run

```bash
python - <<'PY'
import csv
from pathlib import Path

root = Path("data/raw/nih_chestxray14_full")
with (root / "Data_Entry_2017.csv").open(newline="") as f:
    expected = {row["Image Index"] for row in csv.DictReader(f)}
images = list(root.glob("images_???/images/*.png"))
assert len(images) == len(expected) == 112120
assert {p.name for p in images} == expected
assert all(p.stat().st_size > 0 for p in images)
print("Verified 112,120 nonempty image files against the NIH metadata.")
PY
```

If the checkout moved, rebuild any manifests that contain old absolute paths. Keep raw images and credentials out of Git.
