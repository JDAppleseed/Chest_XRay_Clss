"""Benchmark verified end-to-end local classifier inference."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from cxr_poc import SAFETY_NOTICE
from cxr_poc.database.settings import load_local_demo_settings
from cxr_poc.model.benchmark import local_runtime_report, summarize_latency
from cxr_poc.model.inference import LocalModelBundle


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/local_demo.yaml"))
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    if not 0 <= arguments.warmup <= 20:
        parser.error("--warmup must be from 0 to 20.")
    if not 1 <= arguments.repeats <= 100:
        parser.error("--repeats must be from 1 to 100.")

    settings = load_local_demo_settings(arguments.config)
    images = tuple(path.expanduser().resolve() for path in arguments.image)
    missing = [str(path) for path in images if not path.is_file()]
    if missing:
        parser.error(f"Benchmark images do not exist: {missing}")
    bundle = LocalModelBundle.load(
        settings.bundle_dir,
        device=arguments.device or settings.inference_device,
    )
    for _ in range(arguments.warmup):
        for image in images:
            bundle.predict(image)
    _synchronize(bundle.device)

    durations: list[float] = []
    localization_candidate_count = 0
    for _ in range(arguments.repeats):
        for image in images:
            _synchronize(bundle.device)
            started = time.perf_counter()
            result = bundle.predict(image)
            _synchronize(bundle.device)
            durations.append(time.perf_counter() - started)
            localization_candidate_count += len(result.localization_candidates)

    payload = {
        "schema_version": 1,
        "safety_notice": SAFETY_NOTICE,
        "clinical_use": False,
        "benchmark_scope": "end_to_end_decode_preprocess_classify_localize",
        "model_version": bundle.model_version,
        "bundle_manifest_sha256": bundle.bundle_manifest_sha256,
        "device": bundle.device.type,
        "image_count": len(images),
        "warmup_iterations": arguments.warmup,
        "measured_repeats": arguments.repeats,
        "localization_candidate_count": localization_candidate_count,
        "latency": summarize_latency(durations).model_dump(mode="json"),
        "runtime": local_runtime_report(bundle.device).model_dump(mode="json"),
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        output = arguments.output.expanduser().resolve()
        artifacts_root = (Path(__file__).resolve().parents[1] / "artifacts").resolve()
        if not output.is_relative_to(artifacts_root):
            parser.error("--output must remain under ignored artifacts/.")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
