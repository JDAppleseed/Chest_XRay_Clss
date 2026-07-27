from pathlib import Path

import yaml

from cxr_poc import APP_NAME, SAFETY_NOTICE

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


def load_config(name: str) -> dict:
    with (ROOT / "configs" / name).open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def test_package_exposes_required_safety_notice() -> None:
    assert APP_NAME == "chest-xray-cds-poc"
    assert SAFETY_NOTICE == "Educational proof of concept. Not for clinical use."


def test_configuration_profiles_share_safe_model_contract() -> None:
    for filename in ("smoke.yaml", "gpu_smoke.yaml", "full_train.yaml"):
        config = load_config(filename)

        assert config["project"]["educational_only"] is True
        assert config["data"]["labels"] == EXPECTED_LABELS
        assert "No Finding" not in config["data"]["labels"]
        assert config["data"]["patient_id_pattern"] == "^[0-9]+$"
        assert config["data"]["allowed_image_extensions"] == [".png"]
        assert config["data"]["allowed_view_positions"] == ["PA", "AP"]
        assert config["data"]["split"]["strategy"] == "patient"
        assert sum(config["data"]["split"][key] for key in ("train", "validation", "test")) == 1
        assert config["model"]["architecture"] == "densenet121"
        assert config["model"]["version"]
        assert config["model"]["imagenet_pretrained"] is True
        assert config["model"]["image_size"] == 224
        assert config["model"]["grayscale_to_rgb"] is True
        assert config["augmentation"]["horizontal_flip"] is False
        assert config["training"]["loss"] == "bce_with_logits"
        assert config["training"]["optimizer"] == "adamw"
        assert config["training"]["default_threshold"] == 0.5
        assert config["training"].get("resume_from_checkpoint") is None
        assert config["manifest"]["version"] == 1

        if filename != "smoke.yaml":
            assert config["paths"]["metadata_csv"].startswith("/workspace/")
            assert config["paths"]["images_dir"].startswith("/workspace/")
            assert config["paths"]["artifacts_dir"].startswith("/workspace/")
            assert config["training"]["device"] == "cuda"


def test_local_demo_config_keeps_generated_data_under_artifacts() -> None:
    config = load_config("local_demo.yaml")

    assert config["project"]["educational_only"] is True
    assert config["paths"]["bundle_dir"] == "artifacts/model_bundle"
    assert config["paths"]["database_path"].startswith("artifacts/")
    assert config["paths"]["database_path"].endswith(".sqlite3")
    assert 1 <= config["synthetic"]["patient_count"] <= 1000
    assert isinstance(config["synthetic"]["seed"], int)
    assert config["inference"]["device"] in {"auto", "cpu", "mps", "cuda"}
