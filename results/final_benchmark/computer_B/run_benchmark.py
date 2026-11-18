"""Run the computer B benchmark serially; refuse to overwrite prior results."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
IMAGES = [f"kodim{i:02d}" for i in [1, 2, 5, 7, 8, 13, 14, 16, 20, 21]]
SIZES = {
    "greedy": [6, 8, 12, 16, 24, 32],
    "beam_search": [6, 8, 12, 16, 24, 32],
    "local_search": [6, 8, 12, 16, 24, 32],
    "held_karp": [6, 8, 12, 16],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(name, data):
    (OUTPUT / name).write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def validate_data():
    """Verify all strips against the raw RGB image before timing any solver."""
    hashes = {}
    for image in IMAGES:
        raw = ROOT / "data/raw/kodak" / f"{image}.png"
        hashes[str(raw.relative_to(ROOT))] = hashlib.sha256(raw.read_bytes()).hexdigest()
        with Image.open(raw) as picture:
            pixels = np.array(picture.convert("RGB"))
        for n in SIZES["greedy"]:
            instance = ROOT / "data/processed" / image / f"n{n:03d}_seed42"
            meta_path = instance / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta["source_image"], meta["n_strips"], meta["seed"]) != (f"{image}.png", n, 42):
                raise ValueError(f"Metadata mismatch: {instance}")
            permutation = np.random.default_rng(42).permutation(n).tolist()
            if meta["permutation"] != permutation or meta["correct_order"] != np.argsort(permutation).tolist():
                raise ValueError(f"Permutation mismatch: {instance}")
            paths = sorted((instance / "strips").glob("strip_*.png"))
            if len(paths) != n:
                raise ValueError(f"Wrong strip count: {instance}")
            strips = []
            for path in paths:
                with Image.open(path) as strip:
                    strips.append(np.array(strip.convert("RGB")))
            restored = np.concatenate([strips[i] for i in meta["correct_order"]], axis=1)
            if not np.array_equal(restored, pixels):
                raise ValueError(f"Pixel verification failed: {instance}")
            hashes[str(meta_path.relative_to(ROOT))] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    return hashes


def main():
    if (OUTPUT / "run_manifest.json").exists() or any(OUTPUT.glob("*/*.json")):
        raise FileExistsError("Existing benchmark results found; use a new directory for another run.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if branch != "exp/computer-b-benchmark":
        raise RuntimeError(f"Unexpected branch: {branch}")
    print("Verifying all 60 datasets against raw images...", flush=True)
    hashes = validate_data()
    manifest = {
        "computer": "computer_B", "code_commit": commit, "branch": branch,
        "started_at_utc": now(), "status": "running", "total": 220,
        "python": sys.version, "python_executable": sys.executable,
        "numpy": np.__version__, "pillow": PIL.__version__,
        "platform": platform.platform(), "processor": platform.processor(),
        "data_seed": 42, "solver_seed": 42, "timeout_s": 180,
        "solver_kwargs": {}, "sizes": SIZES, "images": IMAGES,
        "effective_defaults": {"beam_width": 100, "local_search_method": "insertion", "local_search_restarts": 10},
        "dataset_validation": "60 instances reconstructed pixel-exactly from strips against raw RGB images",
        "input_sha256": hashes, "commands": [],
    }
    save("run_manifest.json", manifest)
    failures = []
    completed = 0
    with (OUTPUT / "run.log").open("w", encoding="utf-8") as log:
        for algorithm, sizes in SIZES.items():
            for image in IMAGES:
                for n in sizes:
                    destination = OUTPUT / algorithm / f"{image}_n{n}.json"
                    command = [sys.executable, "-m", "src.evaluation", "--algorithm", f"src.{algorithm}:solve",
                               "--image", image, "--n", str(n), "--seed", "42", "--solver-seed", "42",
                               "--timeout", "180", "--output", str(destination.relative_to(ROOT))]
                    label = f"{algorithm}/{image}_n{n}"
                    log.write(f"\n{now()} {label}\n")
                    log.flush()
                    result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    if not destination.exists():
                        manifest.update(status="infrastructure_error", failed_instance=label, finished_at_utc=now())
                        save("run_manifest.json", manifest)
                        raise RuntimeError(f"No result produced for {label}; inspect run.log before retrying.")
                    completed += 1
                    if result.returncode:
                        failures.append({"instance": label, "returncode": result.returncode})
                    manifest["commands"].append(command)
                    save("progress.json", {"updated_at_utc": now(), "completed": completed, "total": 220,
                                           "last_instance": label, "failures": failures})
                    print(f"[{completed}/220] {label}: {'OK' if result.returncode == 0 else 'FAILED'}", flush=True)
        manifest.update(finished_at_utc=now(), completed=completed, failures=failures)
        if failures:
            manifest["status"] = "failed"
        else:
            command = [sys.executable, "scripts/summarize_final_benchmark.py", "--root", str(OUTPUT.relative_to(ROOT))]
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            manifest["summary_returncode"] = result.returncode
            manifest["status"] = "complete" if result.returncode == 0 else "summary_failed"
    save("run_manifest.json", manifest)
    print(f"Benchmark {manifest['status']}: {completed}/220; failures={len(failures)}", flush=True)
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
