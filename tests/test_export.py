import hashlib
import json
import time
from pathlib import Path

import pytest

from qwenft import observability as obs
from qwenft.backends import MockBackend
from qwenft.config import ConfigError, ExportConfig, GateConfig, load_config
from qwenft.evaluation import EvalResult
from qwenft.export import ExportRefusedError, export_run
from qwenft.resilience import FatalError

GOOD = EvalResult(heldout_loss=1.0, perplexity=2.718, exact_match=0.9)
GATE = GateConfig(max_heldout_loss=1.5, min_exact_match=0.5)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    cfg = load_config("qwen3-14b")
    obs.RunManifest.create(cfg, "run-1", {"train": "abc"}).write(tmp_path)
    return tmp_path


def test_failing_gate_blocks_export_and_records_reason(run_dir: Path) -> None:
    bad = EvalResult(heldout_loss=3.0, perplexity=20.0, exact_match=0.1)
    with pytest.raises(ExportRefusedError) as refused:
        export_run(run_dir, MockBackend(), ExportConfig(), bad, gate=GATE)
    assert refused.value.reasons == [
        "heldout_loss=3.0 violates max_heldout_loss=1.5",
        "exact_match=0.1 violates min_exact_match=0.5",
    ]
    assert not (run_dir / "exports").exists()
    recorded = json.loads((run_dir / "run.json").read_text())["export"]
    assert recorded["status"] == "REFUSED"
    assert recorded["reasons"] == refused.value.reasons


@pytest.mark.parametrize(
    ("kind", "files"),
    [
        ("lora", ["adapter.json"]),
        ("merged_16bit", ["model.safetensors"]),
        ("gguf", ["model-q4_k_m.gguf"]),
    ],
)
def test_each_kind_writes_a_sha256_export_manifest(run_dir: Path, kind, files) -> None:
    result = export_run(run_dir, MockBackend(), ExportConfig(kind=kind), GOOD, gate=GATE)
    assert result.path == run_dir / "exports" / kind
    manifest = json.loads((result.path / "export-manifest.json").read_text())
    assert manifest["kind"] == kind
    assert manifest["run_id"] == "run-1"
    assert manifest["metrics"] == GOOD.metrics()
    assert sorted(manifest["files"]) == files
    for name, digest in manifest["files"].items():
        assert digest == hashlib.sha256((result.path / name).read_bytes()).hexdigest()
    recorded = json.loads((run_dir / "run.json").read_text())["export"]
    assert recorded["status"] == "EXPORTED"
    assert recorded["files"] == manifest["files"]


def test_gguf_exports_every_configured_quantization_method(run_dir: Path) -> None:
    cfg = load_config("qwen3-14b", ["export.kind=gguf", "export.quantization=[q4_k_m, q8_0]"])
    result = export_run(run_dir, MockBackend(), cfg.export, GOOD, gate=GATE)
    assert sorted(result.files) == ["model-q4_k_m.gguf", "model-q8_0.gguf"]
    manifest = json.loads((result.path / "export-manifest.json").read_text())
    assert manifest["quantization"] == ["q4_k_m", "q8_0"]


class FakeHub:
    def __init__(self, failures: int = 0) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.failures = failures

    def create_repo(self, repo_id: str, **kwargs: object) -> None:
        self.calls.append(("create_repo", {"repo_id": repo_id, **kwargs}))

    def upload_folder(self, **kwargs: object) -> None:
        self.calls.append(("upload_folder", kwargs))
        if self.failures:
            self.failures -= 1
            raise ConnectionError("hub unavailable")


def test_export_stays_local_by_default(run_dir: Path) -> None:
    hub = FakeHub()
    export_run(run_dir, MockBackend(), ExportConfig(), GOOD, gate=GATE, hub=hub)
    assert hub.calls == []
    assert json.loads((run_dir / "run.json").read_text())["export"]["pushed_to"] is None


def test_push_uploads_export_privately_with_secret_token_and_retries(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_exporttoken")
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    hub = FakeHub(failures=1)
    cfg = load_config("qwen3-14b", {"export.push_to_hub": True, "export.repo_id": "org/model"})
    result = export_run(run_dir, MockBackend(), cfg.export, GOOD, gate=GATE, hub=hub)
    create, *uploads = hub.calls
    assert create == (
        "create_repo",
        {"repo_id": "org/model", "token": "hf_exporttoken", "private": True, "exist_ok": True},
    )
    assert len(uploads) == 2 and len(sleeps) == 1
    _, upload = uploads[-1]
    assert upload["repo_id"] == "org/model"
    assert upload["folder_path"] == str(result.path)
    assert upload["token"] == "hf_exporttoken"
    assert (result.path / "export-manifest.json").is_file()
    run_json = (run_dir / "run.json").read_text()
    assert json.loads(run_json)["export"]["pushed_to"] == "org/model"
    assert "hf_exporttoken" not in run_json


def test_push_without_token_fails_before_exporting(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    hub = FakeHub()
    cfg = ExportConfig(push_to_hub=True, repo_id="org/model")
    with pytest.raises(FatalError, match="HF_TOKEN"):
        export_run(run_dir, MockBackend(), cfg, GOOD, gate=GATE, hub=hub)
    assert hub.calls == []
    assert not (run_dir / "exports").exists()


def test_push_requires_a_repo_id() -> None:
    with pytest.raises(ConfigError, match="repo_id"):
        load_config("qwen3-14b", ["export.push_to_hub=true"])


class FakeTracker(obs.NullTracker):
    def __init__(self) -> None:
        self.params: dict[str, object] = {}
        self.artifacts: list[Path] = []

    def log_params(self, params) -> None:
        self.params.update(params)

    def log_artifact(self, path: Path) -> None:
        self.artifacts.append(path)


def test_tracker_receives_export_outcome_and_manifest(run_dir: Path) -> None:
    tracker = FakeTracker()
    cfg = ExportConfig(kind="gguf")
    result = export_run(run_dir, MockBackend(), cfg, GOOD, gate=GATE, tracker=tracker)
    assert tracker.params == {"export.status": "EXPORTED", "export.kind": "gguf"}
    assert tracker.artifacts == [result.path / "export-manifest.json"]


def test_tracker_records_refused_export(run_dir: Path) -> None:
    tracker = FakeTracker()
    bad = EvalResult(heldout_loss=3.0, perplexity=20.0, exact_match=0.9)
    with pytest.raises(ExportRefusedError):
        export_run(run_dir, MockBackend(), ExportConfig(), bad, gate=GATE, tracker=tracker)
    assert tracker.params == {"export.status": "REFUSED", "export.kind": "lora"}
    assert tracker.artifacts == []


def test_quantization_methods_cannot_name_paths() -> None:
    with pytest.raises(ConfigError):
        load_config("qwen3-14b", ["export.quantization=../q4_k_m"])
