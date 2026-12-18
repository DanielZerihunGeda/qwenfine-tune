import json
import subprocess
from importlib.metadata import version

from qwenft import observability as obs
from qwenft.config import load_config


def test_manifest_round_trip_links_run_inputs_and_trace_to_completion(tmp_path, monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    cfg = load_config("qwen3-14b", {"observability.exporter": "memory", "train.seed": 17})
    run_dir = tmp_path / "sample"
    obs.setup_telemetry(cfg, "sample")
    try:
        with obs.traced("train.run"):
            manifest = obs.RunManifest.create(cfg, "sample", {"train": "abc", "eval": "def"})
            manifest.write(run_dir)
            data = json.loads((run_dir / "run.json").read_text())
            assert data["run_id"] == "sample"
            assert (
                data["git_sha"]
                == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            )
            assert isinstance(data["git_dirty"], bool)
            assert data["config_hash"] == cfg.config_hash()
            assert data["dataset_fingerprints"] == {"train": "abc", "eval": "def"}
            assert data["seed"] == 17
            assert data["versions"]["pydantic"] == version("pydantic")
            assert data["versions"]["unsloth"] is None
            assert data["gpu"] is None
            assert data["trace_id"] == obs.current_trace_id()
            assert data["status"] == "RUNNING"
            assert data["ended_at"] is None
    finally:
        obs.shutdown()
    manifest.finish(obs.RunStatus.FAILED)
    manifest.write(run_dir)
    result = obs.RunManifest.read(run_dir)
    assert result == manifest
    assert result.status == "FAILED"
    assert result.ended_at >= result.started_at


def test_redacts_manifest_without_git_or_optional_dependencies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GH_TOKEN", 'plain"token')
    cfg = load_config("qwen3-14b")
    manifest = obs.RunManifest.create(
        cfg, 'plain"token', {"train": "hf_secret0123456789abcdefghij"}
    )
    manifest.export = {"GH_TOKEN": "private"}
    manifest.write(tmp_path)
    result = obs.RunManifest.read(tmp_path)
    assert result.git_sha is None and result.git_dirty is None
    assert result.run_id == "[REDACTED]"
    assert result.dataset_fingerprints == {"train": "[REDACTED]"}
    assert result.export == {"GH_TOKEN": "[REDACTED]"}
