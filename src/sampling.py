"""Muestra oficial y verificación de sus índices."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_SEED = 15
WORK_FRACTION = 0.80
SOURCE_SHA256 = "b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9"
SAMPLE_INDICES = f"work_sample_seed{GROUP_SEED}_indices.txt"
SAMPLE_MANIFEST = f"work_sample_seed{GROUP_SEED}_manifest.json"
PARTITIONS_MANIFEST = f"phase3_partitions_seed{GROUP_SEED}_manifest.json"


def stratified_work_indices(frame: pd.DataFrame) -> np.ndarray:
    rng = np.random.RandomState(GROUP_SEED)
    selected = []
    for _, group in frame.groupby("Revenue", sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        selected.append(indices[:round(len(indices) * WORK_FRACTION)])
    return np.sort(np.concatenate(selected))


def freeze_work_sample(csv_path: Path, split_dir: Path) -> dict:
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("SHA-256 del CSV original inesperado")
    data = pd.read_csv(csv_path)
    indices = stratified_work_indices(data)
    content = "".join(f"{index}\n" for index in indices).encode("utf-8")
    manifest = {
        "source_file": csv_path.name,
        "source_sha256": SOURCE_SHA256,
        "seed": GROUP_SEED,
        "fraction": WORK_FRACTION,
        "stratification_variable": "Revenue",
        "algorithm": "numpy RandomState; shuffle within sorted target classes; round(class_n*0.80); concatenate and sort",
        "index_base": 0,
        "indices_file": SAMPLE_INDICES,
        "indices_sha256": hashlib.sha256(content).hexdigest(),
        "rows": len(indices),
    }
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / SAMPLE_INDICES).write_bytes(content)
    (split_dir / SAMPLE_MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
