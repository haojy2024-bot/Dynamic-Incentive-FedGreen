import csv
import json
import os
import sys
from argparse import Namespace
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from analyze_incentive_results import _indexed_run_sources
from experiment_artifacts import (
    SCHEMA_VERSION,
    configuration_hash,
    initialize_run_artifacts,
    write_artifact_manifest,
    write_csv,
    write_data_artifacts,
    write_json,
    write_run_status,
)


def _arguments(results_root):
    return Namespace(
        experiment="emnist",
        method="Incentive-FedGreen",
        seed=1234,
        results_root=str(results_root),
        experiment_group="group",
        experiment_name="formal",
        suite_task_id="task0001",
    )


def _config(beta=0.5):
    return SimpleNamespace(
        mechanism="Incentive-FedGreen",
        alpha=1.0,
        beta=beta,
        gamma=0.0,
    )


def test_configuration_hash_ignores_output_location_but_tracks_mechanism_parameters(tmp_path):
    first = _arguments(tmp_path / "one")
    second = _arguments(tmp_path / "two")
    assert configuration_hash(first, _config()) == configuration_hash(second, _config())
    assert configuration_hash(first, _config()) != configuration_hash(first, _config(beta=0.25))


def test_run_artifacts_capture_provenance_data_and_completion(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    args = _arguments(tmp_path)
    run_info = {
        "run_id": "run_test",
        "run_key": "emnist/seed1234/Incentive-FedGreen/run_test",
        "config_hash": configuration_hash(args, _config()),
        "result_dir": str(run_dir),
        "started_at_utc": "2026-07-31T00:00:00+00:00",
    }
    initialize_run_artifacts(str(run_dir), args, _config(), run_info)
    write_data_artifacts(
        str(run_dir),
        {"schema_version": SCHEMA_VERSION, "partition_fingerprint_sha256": "abc"},
        [{"client_id": 1, "train_samples": 10}],
    )
    write_run_status(str(run_dir), "completed", last_completed_round=3)
    write_artifact_manifest(str(run_dir))

    with open(run_dir / "run_status.json", "r", encoding="utf-8") as handle:
        status = json.load(handle)
    assert status["status"] == "completed"
    assert status["last_completed_round"] == 3
    assert (run_dir / "run_command.txt").is_file()
    assert (run_dir / "environment.json").is_file()
    assert (run_dir / "data_artifacts" / "client_partition_manifest.csv").is_file()

    with open(run_dir / "artifact_manifest.csv", "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paths = {row["relative_path"] for row in rows}
    assert "run_config.json" in paths
    assert "run_status.json" in paths
    assert all(row["sha256"] for row in rows)


def test_real_config_persists_original_paper_units(tmp_path):
    from incentive import IncentiveConfig
    config = IncentiveConfig(carbon_utility_scale=.005)
    initialize_run_artifacts(str(tmp_path), _arguments(tmp_path), config, {})
    payload = json.loads((tmp_path / "run_config.json").read_text(encoding="utf-8"))
    assert payload["paper_alignment"]["symbols"]["beta"] == .0025
    assert payload["paper_alignment"]["symbols"]["mu"] == .005
    assert payload["incentive_config"]["beta"] == .5


def _write_indexed_group(group_dir, include_summary=True):
    run_dir = group_dir / "emnist" / "seed1234" / "Incentive-FedGreen" / "run_test"
    run_dir.mkdir(parents=True)
    global_path = run_dir / "global_rounds.csv"
    client_path = run_dir / "client_rounds.csv"
    summary_path = run_dir / "summary.csv"
    write_csv(str(global_path), ["round", "result_id"], [{"round": 1, "result_id": "run_test"}])
    write_csv(str(client_path), ["round", "client_id"], [{"round": 1, "client_id": 1}])
    if include_summary:
        write_csv(str(summary_path), ["final_accuracy"], [{"final_accuracy": 0.8}])
    write_json(str(run_dir / "run_config.json"), {"schema_version": SCHEMA_VERSION})
    write_json(str(run_dir / "run_status.json"), {"schema_version": SCHEMA_VERSION, "status": "completed"})
    write_artifact_manifest(str(run_dir))
    write_json(
        str(group_dir / "manifest.json"),
        {
            "schema_version": SCHEMA_VERSION,
            "status": "completed",
            "runs": [{
                "task_id": "task0001",
                "dataset": "emnist",
                "seed": 1234,
                "mechanism": "Incentive-FedGreen",
                "status": "completed",
            }],
        },
    )
    index_fields = [
        "schema_version", "suite_task_id", "status", "run_key", "global_rounds_csv",
        "client_rounds_csv", "summary_csv", "run_config_json", "run_status_json",
        "artifact_manifest_csv",
    ]
    write_csv(
        str(group_dir / "index.csv"),
        index_fields,
        [{
            "schema_version": SCHEMA_VERSION,
            "suite_task_id": "task0001",
            "status": "completed",
            "run_key": "emnist/seed1234/Incentive-FedGreen/run_test",
            "global_rounds_csv": str(global_path),
            "client_rounds_csv": str(client_path),
            "summary_csv": str(summary_path),
            "run_config_json": str(run_dir / "run_config.json"),
            "run_status_json": str(run_dir / "run_status.json"),
            "artifact_manifest_csv": str(run_dir / "artifact_manifest.csv"),
        }],
    )


def test_indexed_sources_accept_complete_package_and_reject_missing_artifact(tmp_path):
    complete_group = tmp_path / "complete"
    incomplete_group = tmp_path / "incomplete"
    _write_indexed_group(complete_group, include_summary=True)
    _write_indexed_group(incomplete_group, include_summary=False)

    sources, report, issues = _indexed_run_sources(str(complete_group))
    assert not issues
    assert len(sources["global_rounds"]) == 1
    assert report[0]["validation_status"] == "complete"

    _, report, issues = _indexed_run_sources(str(incomplete_group))
    assert issues
    assert report[0]["validation_status"] == "incomplete"
    assert "summary_csv is missing" in report[0]["issue"]


def test_indexed_sources_rebase_missing_linux_paths_after_download(tmp_path):
    group = tmp_path / "downloaded"
    _write_indexed_group(group, include_summary=True)
    index_path = group / "index.csv"
    with open(index_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    for column in (
        "global_rounds_csv", "client_rounds_csv", "summary_csv", "run_config_json",
        "run_status_json", "artifact_manifest_csv",
    ):
        rows[0][column] = "/root/autodl-tmp/results/run_test/" + os.path.basename(rows[0][column])
    write_csv(str(index_path), fields, rows)

    sources, report, issues = _indexed_run_sources(str(group))

    assert not issues
    assert report[0]["validation_status"] == "complete"
    assert len(sources["summary"]) == 1
