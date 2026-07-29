# Local data directory

Dataset content is intentionally excluded from Git. Do not place real patient
data in this project.

The data layer implements NIH ChestX-ray14 metadata validation, complete-patient
smoke sampling, versioned manifests, checksums, and patient-level splitting.

Expected local paths are reserved as follows:

```text
data/
├── raw/
│   ├── Data_Entry_2017.csv  # NIH metadata (ignored)
│   └── images/              # PNGs may be nested below this path (ignored)
└── manifests/               # generated manifests and checksums (ignored)
```

`No Finding` will be treated as the absence of the 14 extracted target labels,
not as evidence that a person is healthy.

## Required metadata

Column names are configuration-driven. The supplied profiles expect:

- `Image Index`: unique basename-only `.png` filename
- `Patient ID`: non-empty numeric NIH patient identifier
- `Finding Labels`: pipe-delimited labels from the configured 14-label vocabulary,
  or `No Finding` by itself
- `View Position`: `PA` or `AP`

The pipeline fails closed on missing columns, invalid or duplicate values, unknown
labels, `No Finding` mixed with a positive label, unsupported views, unavailable
images, or ambiguous duplicate image filenames.

## Build the smoke manifest

From an activated project environment:

```bash
python scripts/build_manifest.py --config configs/smoke.yaml
```

Relative data paths are resolved from the repository root. `sample_size` is an
image-count target: the result may be slightly larger because all rows for each
selected patient are retained and all three splits must contain a patient.

The command creates:

```text
data/manifests/
├── split_manifest_v1.csv
├── split_manifest_v1.metadata.json
└── split_manifest_v1.sha256
```

The CSV contains the configured label order as `target_<label>` binary columns.
The metadata JSON records the seed, source/configuration checksums, split counts,
train/validation label prevalence, patient-isolation result, and reserved-test
policy. Test label statistics are withheld. Generated manifests remain local and
ignored; their checksum is the identifier that later training bundles must
preserve.

Do not inspect or use test rows to make training, architecture, early-stopping, or
threshold decisions. Increment `manifest.version` for a changed dataset or split
contract instead of silently replacing an existing version.

## Real local smoke source

Install the optional data extra and prepare a 32-image real NIH-derived fixture:

```bash
python -m pip install -e '.[data]'
python scripts/prepare_real_smoke_data.py --sample-size 32
```

The script downloads only `Data_Entry_2017.csv` through KaggleHub. It uses a public
Hugging Face dataset view to obtain small image representations, retaining only
rows that match exactly one Kaggle metadata record on patient ID, labels, age,
gender, and view position. The ignored `data/raw/smoke_source.json` records source
revision, source row identifiers, checksums, and the pixel-provenance limitation.

These images are real NIH-derived radiographs, but the mirror-served pixels are
decoded and re-saved as PNG rather than copied byte-for-byte from the official NIH
archives. Use the full Kaggle download for official archive pixels.

## Full local download

The complete Kaggle dataset can be downloaded to the ignored local data area with:

```python
import kagglehub

kagglehub.dataset_download(
    "nih-chest-xrays/data",
    output_dir="data/raw/nih_chestxray14_full",
)
```

Expect roughly 42–45 GB of downloaded data plus any space used to extract nested
image archives. Full model training remains a RunPod milestone; local copies are
for inspection and selectively trimmed smoke runs.

Prepare the configured smoke subset from that complete package with:

```bash
python scripts/prepare_archive_subset.py \
  --config configs/smoke.yaml \
  --dataset-root data/raw/nih_chestxray14_full \
  --overwrite
```

The script uses the configured seed and sample-size target, retains every image
row for each selected patient, and can read loose PNG files or nested ZIP/TAR
archives. It copies the full metadata CSV and only the selected images to the
paths configured by `smoke.yaml`. `archive_subset_source.json` records the source
container/member and SHA-256 for every copied image. Run the manifest builder
afterward to validate the data and assign patient-isolated splits.

The 1024-pixel research profiles expect the full local package:

```text
data/raw/nih_chestxray14_full/
├── Data_Entry_2017.csv
├── BBox_List_2017.csv
└── images_*/images/*.png
```

`configs/highres_local.yaml` uses the complete classification manifest under
`data/full_manifests/`. `configs/localization_1024.yaml` verifies the supplied
box CSV against that same patient split and writes its own ignored manifest under
`data/localization_manifests/`. Dataset files and generated manifests must remain
untracked.
