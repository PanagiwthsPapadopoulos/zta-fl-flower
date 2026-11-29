"""Locked, immutable artifact sets. Consumers link to a fully validated publication."""
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile

from src.shared.data.artifact_manifest import (
    base_provenance, partition_provenance, file_digest, validate_artifact,
)
from src.shared.utils.storage import require_space


def cache_identity(config):
    from src.shared.data.data_loader import DATASET_METADATA
    dataset = str(config["dataset"]).lower()
    base = base_provenance(dataset, config["dataset_path"], DATASET_METADATA[dataset]["classes"],
                           config["random_seed"], config["simulate_global_leakage"],
                           config["apply_smote"], config["test_split"], config["val_split"])
    partition = partition_provenance(config)
    builder = Path(__file__).resolve().parents[3] / "scripts/setup/build_artifacts.py"
    identity = {"base": base, "partition": partition, "builder_sha256": file_digest(builder),
                "packages": {p: importlib.metadata.version(p)
                             for p in ("torch", "numpy", "scikit-learn", "imbalanced-learn")}}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return key, identity


def validate_set(folder, identity):
    base, partition = identity["base"], identity["partition"]
    prefix = f"{base['dataset']}_leakage_{base['simulate_global_leakage']}_smote_{base['apply_smote']}"
    names = [f"{prefix}_{split}.pt" for split in ("train", "val", "test")]
    names += [f"{prefix}_edge_{i}.pt" for i in range(sum(partition["topology"]))]
    manifest = folder / f"{prefix}_manifest.json"
    for name in names:
        if (folder / name).is_symlink():
            raise ValueError(f"Cache tensors must be regular files: {folder / name}")
        value = validate_artifact(folder / name, manifest, base, partition)
    if set(value["artifacts"]) != set(names):
        raise ValueError("Cached artifact inventory does not match the requested topology")


def prepare_cached_artifacts(config, cache_root, build, reserve):
    key, identity = cache_identity(config)
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    target = Path(config["dataset_path"]).parent.parent / "artifacts"
    if target.exists() or target.is_symlink():
        raise ValueError(f"Refusing to overwrite run artifact directory: {target}")
    published = cache_root / key
    with (cache_root / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require_space(cache_root, reserve)
        if published.exists():
            if json.loads((published / "cache_identity.json").read_text()) != identity:
                raise ValueError(f"Cache identity mismatch: {published}")
            # Fail closed on corruption; existing runs may still reference this set.
            validate_set(published, identity)
            print(f"Reusing verified dataset artifacts: {published}", flush=True)
        else:
            stage = Path(tempfile.mkdtemp(prefix=f".building-{key}-", dir=cache_root))
            try:
                raw = stage / "raw" / Path(config["dataset_path"]).name
                raw.parent.mkdir()
                raw.symlink_to(Path(config["dataset_path"]).resolve())
                staged_config = {**config, "dataset_path": str(raw)}
                build(staged_config)
                artifacts = stage / "artifacts"
                validate_set(artifacts, identity)
                (artifacts / "cache_identity.json").write_text(json.dumps(identity, indent=2))
                # Atomically publish only after the entire set and all hashes pass.
                for child in artifacts.iterdir():
                    child.chmod(0o444)
                artifacts.rename(published)
                published.chmod(0o555)
                print(f"Published dataset artifact cache: {published}", flush=True)
            finally:
                shutil.rmtree(stage)
        # No fallback to copies: even across filesystems this adds no tensor duplication.
        target.symlink_to(published.resolve(), target_is_directory=True)
