from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from cxr_poc.demo_images import (
    DemoImageCatalogError,
    assign_local_demo_image,
    render_localization_overlay,
    render_terminal_xray,
)
from cxr_poc.model.localization import BoundingBoxCandidate


def _write_manifest(path: Path, rows: tuple[dict[str, str], ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "manifest_version",
                "split",
                "patient_id",
                "image_filename",
                "view_position",
                "finding_labels",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def test_subject_assignment_is_deterministic_train_only_and_label_blind(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for filename, level in (
        ("group-10.png", 40),
        ("group-20.png", 110),
        ("reserved-test.png", 220),
    ):
        Image.new("L", (64, 48), color=level).save(image_dir / filename)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        (
            {
                "manifest_version": "1",
                "split": "test",
                "patient_id": "1",
                "image_filename": "reserved-test.png",
                "view_position": "PA",
                "finding_labels": "Pneumonia",
            },
            {
                "manifest_version": "1",
                "split": "train",
                "patient_id": "20",
                "image_filename": "group-20.png",
                "view_position": "AP",
                "finding_labels": "Mass",
            },
            {
                "manifest_version": "1",
                "split": "train",
                "patient_id": "10",
                "image_filename": "group-10.png",
                "view_position": "PA",
                "finding_labels": "No Finding",
            },
        ),
    )

    first = assign_local_demo_image(
        synthetic_patient_key="SYN-000001",
        manifest_path=manifest,
        image_dir=image_dir,
        source_dataset="NIH ChestX-ray14 test catalog",
    )
    repeated = assign_local_demo_image(
        synthetic_patient_key="SYN-000001",
        manifest_path=manifest,
        image_dir=image_dir,
        source_dataset="NIH ChestX-ray14 test catalog",
    )
    second = assign_local_demo_image(
        synthetic_patient_key="SYN-000002",
        manifest_path=manifest,
        image_dir=image_dir,
        source_dataset="NIH ChestX-ray14 test catalog",
    )

    assert first == repeated
    assert first.image_filename == "group-10.png"
    assert second.image_filename == "group-20.png"
    assert first.manifest_split == "train"
    assert second.view_position == "AP"
    assert first.reference_labels_withheld is True
    serialized = first.model_dump_json()
    assert "finding_labels" not in serialized
    assert "No Finding" not in serialized
    assert "reserved-test.png" not in serialized


def test_terminal_renderer_shows_pixels_with_color_and_plain_text_fallback(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "gradient.png"
    Image.linear_gradient("L").resize((64, 64)).save(image_path)

    plain = render_terminal_xray(image_path, width=24, use_ansi_color=False)
    color = render_terminal_xray(image_path, width=24, use_ansi_color=True)

    assert plain
    assert all(len(line) == 24 for line in plain)
    assert len(set("".join(plain))) > 2
    assert color
    assert "\x1b[38;2;" in color[0]
    assert "▀" in color[0]


def test_localization_overlay_preserves_source_and_draws_red_candidate(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "source.png"
    output_path = tmp_path / "derived" / "overlay.png"
    Image.new("L", (128, 96), color=80).save(image_path)
    source_bytes = image_path.read_bytes()
    candidate = BoundingBoxCandidate(
        label_index=2,
        label="Effusion",
        classification_probability=0.82,
        classification_threshold=0.3,
        x_min=20,
        y_min=18,
        x_max=100,
        y_max=78,
        image_width=128,
        image_height=96,
        heatmap_threshold=0.6,
        feature_map_width=7,
        feature_map_height=7,
    )

    rendered_path = render_localization_overlay(
        image_path,
        (candidate,),
        output_path=output_path,
    )

    assert rendered_path == output_path.resolve()
    assert image_path.read_bytes() == source_bytes
    with Image.open(rendered_path) as overlay:
        assert overlay.mode == "RGB"
        assert overlay.getpixel((20, 18)) == (255, 0, 0)


def test_localization_overlay_rejects_source_replacement_and_dimension_mismatch(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "source.png"
    Image.new("L", (64, 64), color=80).save(image_path)
    candidate = BoundingBoxCandidate(
        label_index=4,
        label="Mass",
        classification_probability=0.7,
        classification_threshold=0.3,
        x_min=2,
        y_min=2,
        x_max=30,
        y_max=30,
        image_width=32,
        image_height=32,
        heatmap_threshold=0.6,
        feature_map_width=7,
        feature_map_height=7,
    )

    with pytest.raises(DemoImageCatalogError, match="cannot replace"):
        render_localization_overlay(image_path, (candidate,), output_path=image_path)
    with pytest.raises(DemoImageCatalogError, match="dimensions"):
        render_localization_overlay(
            image_path,
            (candidate,),
            output_path=tmp_path / "overlay.png",
        )


def test_subject_assignment_honors_configured_train_image_override(
    tmp_path: Path,
) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for filename, level in (("default.png", 40), ("strong-demo.png", 180)):
        Image.new("L", (64, 48), color=level).save(image_dir / filename)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        (
            {
                "manifest_version": "1",
                "split": "train",
                "patient_id": "10",
                "image_filename": "default.png",
                "view_position": "PA",
                "finding_labels": "No Finding",
            },
            {
                "manifest_version": "1",
                "split": "train",
                "patient_id": "20",
                "image_filename": "strong-demo.png",
                "view_position": "AP",
                "finding_labels": "Mass",
            },
        ),
    )

    assignment = assign_local_demo_image(
        synthetic_patient_key="SYN-000001",
        manifest_path=manifest,
        image_dir=image_dir,
        source_dataset="NIH ChestX-ray14 test catalog",
        image_filename_override="strong-demo.png",
    )

    assert assignment.image_filename == "strong-demo.png"
    assert assignment.source_group_id == "20"
    assert assignment.view_position == "AP"
    assert assignment.reference_labels_withheld is True
