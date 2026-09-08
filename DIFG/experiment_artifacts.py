"""Persistence helpers for auditable DICFL experiment packages."""

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np


SCHEMA_VERSION = "2.5"
SUPPORTED_SCHEMA_VERSIONS = frozenset({"2.1", "2.2", "2.3", "2.4", SCHEMA_VERSION})
_VOLATILE_ARGUMENTS = {
    "experiment_group",
    "experiment_name",
    "logs_root",
    "results_root",
    "save_path",
    "suite_task_id",
}


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def fs_path(path):
    """Return a Windows extended path while keeping stored paths portable."""
    absolute = os.path.abspath(os.fspath(path))
    if os.name != "nt" or absolute.startswith("\\\\?\\"):
        return absolute
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return value


def _atomic_write_text(path, text):
    os.makedirs(fs_path(os.path.dirname(os.path.abspath(path))), exist_ok=True)
    temporary_path = f"{path}.tmp-{os.getpid()}"
    with open(fs_path(temporary_path), "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(fs_path(temporary_path), fs_path(path))


def write_json(path, payload):
    serialized = json.dumps(json_safe(payload), indent=2, sort_keys=True, ensure_ascii=False)
    _atomic_write_text(path, serialized + "\n")


def write_csv(path, fieldnames, rows):
    os.makedirs(fs_path(os.path.dirname(os.path.abspath(path))), exist_ok=True)
    temporary_path = f"{path}.tmp-{os.getpid()}"
    with open(fs_path(temporary_path), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(fs_path(temporary_path), fs_path(path))


def configuration_hash(args, config):
    arguments = {
        key: value
        for key, value in vars(args).items()
        if key not in _VOLATILE_ARGUMENTS
    }
    payload = {
        "arguments": json_safe(arguments),
        "incentive_config": json_safe(vars(config)),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run_git(repo_root, arguments):
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_snapshot(repo_root):
    status = _run_git(repo_root, ["status", "--porcelain"])
    return {
        "revision": _run_git(repo_root, ["rev-parse", "HEAD"]),
        "branch": _run_git(repo_root, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "is_dirty": None if status is None else bool(status),
    }


def _package_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_snapshot():
    cuda = {
        "available": False,
        "runtime_version": None,
        "device_count": 0,
        "devices": [],
    }
    try:
        import torch

        cuda.update({
            "available": bool(torch.cuda.is_available()),
            "runtime_version": torch.version.cuda,
            "device_count": int(torch.cuda.device_count()),
            "devices": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        })
    except (ImportError, RuntimeError):
        pass

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            package: _package_version(package)
            for package in (
                "numpy",
                "pandas",
                "matplotlib",
                "scikit-learn",
                "torch",
                "torchvision",
                "tensorboardX",
            )
        },
        "cuda": cuda,
    }


def initialize_run_artifacts(output_dir, args, config, run_info):
    created_at = run_info.get("started_at_utc") or utc_now_iso()
    repo_root = os.path.dirname(os.path.abspath(__file__))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": created_at,
        "run": run_info,
        "arguments": vars(args).copy(),
        "incentive_config": vars(config).copy(),
        "git": git_snapshot(repo_root),
    }
    if callable(getattr(config, "paper_symbol_parameters", None)):
        payload["paper_alignment"] = {
            "version": "original_symbols_20260907",
            "symbols": config.paper_symbol_parameters(),
            "carbon_basis": "unscaled_C_i",
            "contribution_basis": "Q_FL_cumulative",
        }
    write_json(os.path.join(output_dir, "run_config.json"), payload)
    _atomic_write_text(
        os.path.join(output_dir, "run_command.txt"),
        subprocess.list2cmdline(sys.argv) + "\n",
    )
    write_json(os.path.join(output_dir, "environment.json"), environment_snapshot())
    write_run_status(
        output_dir,
        "running",
        started_at_utc=created_at,
        last_completed_round=0,
    )


def write_run_status(output_dir, status, **updates):
    path = os.path.join(output_dir, "run_status.json")
    payload = {}
    if os.path.exists(fs_path(path)):
        try:
            with open(fs_path(path), "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload.update({
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "updated_at_utc": utc_now_iso(),
    })
    payload.update(updates)
    if status in {"completed", "failed"}:
        payload["finished_at_utc"] = utc_now_iso()
    write_json(path, payload)


def write_data_artifacts(output_dir, manifest, partition_rows):
    data_root = os.path.join(output_dir, "data_artifacts")
    os.makedirs(fs_path(data_root), exist_ok=True)
    write_json(os.path.join(data_root, "dataset_manifest.json"), manifest)
    fields = []
    for row in partition_rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    write_csv(
        os.path.join(data_root, "client_partition_manifest.csv"),
        fields or ["client_id"],
        partition_rows,
    )


_ARTIFACT_DESCRIPTIONS = {
    "artifact_manifest.csv": ("manifest", True, "Artifact inventory and integrity hashes"),
    "client_rounds.csv": ("canonical_data", True, "Client candidate, selection, and realized outcomes by round"),
    "client_partition_manifest.csv": ("provenance", True, "Client partition and dynamic-profile fingerprints"),
    "dataset_manifest.json": ("provenance", True, "Dataset and partition provenance"),
    "environment.json": ("provenance", True, "Runtime and dependency environment"),
    "global_rounds.csv": ("canonical_data", True, "Global round metrics and solver diagnostics"),
    "metrics.json": ("metadata", False, "Lightweight compatibility index for canonical result tables"),
    "run_command.txt": ("provenance", True, "Exact process command"),
    "run_config.json": ("provenance", True, "Arguments, mechanism configuration, and source revision"),
    "run_status.json": ("status", True, "Run lifecycle and completion state"),
    "summary.csv": ("canonical_data", True, "One-row run summary"),
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(fs_path(path), "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_manifest(output_dir):
    rows = []
    logical_root = os.path.abspath(output_dir)
    walk_root = fs_path(logical_root)
    for root, _, filenames in os.walk(walk_root):
        for filename in sorted(filenames):
            if filename == "artifact_manifest.csv" or ".tmp-" in filename:
                continue
            path = os.path.join(root, filename)
            relative_path = os.path.relpath(path, walk_root).replace(os.sep, "/")
            artifact_type, canonical, description = _ARTIFACT_DESCRIPTIONS.get(
                filename,
                ("log" if "tensorboard" in relative_path else "data", False, "Experiment artifact"),
            )
            rows.append({
                "relative_path": relative_path,
                "artifact_type": artifact_type,
                "canonical": int(canonical),
                "size_bytes": os.path.getsize(path),
                "sha256": file_sha256(path),
                "description": description,
            })
    write_csv(
        os.path.join(output_dir, "artifact_manifest.csv"),
        ["relative_path", "artifact_type", "canonical", "size_bytes", "sha256", "description"],
        rows,
    )
