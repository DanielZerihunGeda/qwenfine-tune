import json
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import fsspec
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from qwenft.checkpoints import CheckpointCorruptError, CheckpointStore, StoreSettings


@pytest.fixture(params=["file", "memory"])
def uri(request, tmp_path):
    if request.param == "memory":
        return f"memory://checkpoints/{uuid4().hex}"
    return str(tmp_path / "store")


@pytest.fixture
def adapter(tmp_path):
    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "nested/weights").write_bytes(b"abc")
    return source


def test_checkpoint_survives_reopening_store(uri, adapter, tmp_path):
    store = CheckpointStore(StoreSettings(uri, run_id="run1", config_hash="config"))
    state = {"batch_position": 8, "lr": 0.0001}
    saved = store.save(4, adapter, {"loss": 0.4}, state=state)
    with fsspec.open(f"{saved.uri}/manifest.json") as stream:
        manifest = json.load(stream)
    assert manifest["step"] == 4
    assert manifest["run_id"] == "run1"
    assert manifest["config_hash"] == "config"
    assert manifest["metrics"] == {"loss": 0.4}
    assert manifest["created_at"]
    assert manifest["files"] == {
        "nested/weights": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }
    store = CheckpointStore(StoreSettings(uri, run_id="run1", config_hash="config"))
    latest = store.latest_good()
    assert latest == saved
    assert latest.state == state
    store.verify(latest)
    destination = tmp_path / "restored"
    store.restore(latest, destination)
    assert (destination / "nested/weights").read_bytes() == b"abc"


def test_modified_weights_force_fallback_without_restoring_bad_data(uri, adapter, tmp_path):
    store = CheckpointStore(StoreSettings(uri))
    previous = store.save(9, adapter, {})
    bad = store.save(10, adapter, {})
    with fsspec.open(f"{bad.uri}/nested/weights", "wb") as stream:
        stream.write(b"xyz")

    with pytest.raises(CheckpointCorruptError):
        store.verify(bad)
    destination = tmp_path / "dest"
    with pytest.raises(CheckpointCorruptError):
        store.restore(bad, destination)
    assert not destination.exists()
    assert store.latest_good() == previous


@pytest.mark.parametrize(
    "mutation", ["add", "remove", "remove_manifest", "manifest_directory", "bad_json", "alter_step"]
)
def test_integrity_covers_entire_file_set_and_manifest(uri, adapter, mutation):
    store = CheckpointStore(StoreSettings(uri))
    saved = store.save(3, adapter, {})
    fs, prefix = fsspec.core.url_to_fs(saved.uri)
    manifest = f"{prefix}/manifest.json"
    if mutation == "add":
        fs.pipe_file(f"{prefix}/extra", b"unknown")
    elif mutation == "remove":
        fs.rm(f"{prefix}/nested/weights")
    elif mutation == "remove_manifest":
        fs.rm(manifest)
    elif mutation == "manifest_directory":
        fs.rm(manifest)
        fs.mkdir(manifest)
    elif mutation == "bad_json":
        fs.pipe_file(manifest, b"broken")
    else:
        content = json.loads(fs.cat_file(manifest))
        content["step"] = 42
        fs.pipe_file(manifest, json.dumps(content).encode())
    with pytest.raises(CheckpointCorruptError):
        store.verify(saved)
    assert store.latest_good() is None


def test_unsafe_manifest_never_writes_outside_restore_directory(adapter, tmp_path):
    store = CheckpointStore(StoreSettings(f"memory://{uuid4().hex}"))
    saved = store.save(2, adapter, {})
    fs, prefix = fsspec.core.url_to_fs(saved.uri)
    content = json.loads(fs.cat_file(f"{prefix}/manifest.json"))
    content["files"]["../escape"] = content["files"]["nested/weights"]
    data = json.dumps(content).encode()
    fs.pipe_file(f"{prefix}/../escape", b"abc")
    fs.pipe_file(f"{prefix}/manifest.json", data)
    fs.pipe_file(f"{prefix}/_SUCCESS", sha256(data).hexdigest().encode())
    assert store.latest_good() is None
    with pytest.raises(CheckpointCorruptError):
        store.restore(saved, tmp_path / "dest")
    assert not (tmp_path / "escape").exists()


def test_partial_publication_invisible_even_when_replacing_same_step(uri, adapter):
    store = CheckpointStore(StoreSettings(uri))
    assert store.latest_good() is None
    original = store.save(8, adapter, {}, state={"lr": 0.01})
    (adapter / "manifest.json").write_text("reserved")
    with pytest.raises(ValueError, match="reserved"):
        store.save(8, adapter, {}, state={"lr": 0.005})
    assert store.latest_good() == original
    (adapter / "manifest.json").unlink()
    replacement = store.save(8, adapter, {}, state={"lr": 0.005})
    assert replacement.uri != original.uri
    assert store.latest_good() == replacement
    fs, prefix = fsspec.core.url_to_fs(replacement.uri)
    fs.rm(f"{prefix}/_SUCCESS")
    assert store.latest_good() is None


@pytest.mark.parametrize("run_id,config_hash", [("one", "v2"), ("two", "v1")])
def test_stores_scope_resume_and_retention_to_same_run_and_config(
    uri, adapter, run_id, config_hash
):
    store = CheckpointStore(StoreSettings(uri, run_id="one", config_hash="v1"))
    saved = store.save(8, adapter, {})
    other = CheckpointStore(StoreSettings(uri, run_id=run_id, config_hash=config_hash))
    assert other.latest_good() is None
    with pytest.raises(CheckpointCorruptError):
        other.verify(saved)
    other.save(8, adapter, {})
    assert store.latest_good() == saved


@pytest.mark.parametrize("keep_last,keep_best", [(3, True), (1, False)])
def test_retention_keeps_last_n_plus_current_eval_best(uri, adapter, keep_last, keep_best):
    store = CheckpointStore(StoreSettings(uri, keep_last=keep_last, keep_best=keep_best))
    assert store.best() is None
    saved = [
        store.save(step, adapter, {"loss": loss}, is_best_candidate=step in (1, 2))
        for step, loss in enumerate([0.4, 0.1, 0.3, 0.2, 0.2, 0.2], start=1)
    ]
    assert store.latest_good() == saved[-1]
    assert store.best() == (saved[1] if keep_best else None)
    for ckpt in saved:
        fs, prefix = fsspec.core.url_to_fs(ckpt.uri)
        assert fs.exists(prefix) == (ckpt in saved[-keep_last:] or (keep_best and ckpt == saved[1]))


def test_save_recovers_from_interrupted_object_upload(adapter):
    class InterruptedStorage(MemoryFileSystem):
        protocol = "interrupted"
        interrupted = False

        def pipe_file(self, path, value, **options):
            if path.endswith("/_SUCCESS") and not self.interrupted:
                self.interrupted = True
                raise TimeoutError("upload interrupted")
            return super().pipe_file(path, value, **options)

    fsspec.register_implementation("interrupted", InterruptedStorage)
    store = CheckpointStore(StoreSettings(f"interrupted://{uuid4().hex}"))
    saved = store.save(3, adapter, {})
    assert store.latest_good() == saved


def test_save_refuses_symlink_outside_adapter(uri, adapter, tmp_path):
    secret = tmp_path / "private"
    secret.write_bytes(b"do not upload")
    (adapter / "link").symlink_to(secret)
    store = CheckpointStore(StoreSettings(uri))
    with pytest.raises(ValueError, match="symlink"):
        store.save(7, adapter, {})
    assert store.latest_good() is None


def test_verify_rejects_replaced_files_linked_outside_checkpoint(adapter, tmp_path):
    store = CheckpointStore(StoreSettings(str(tmp_path / "store")))
    ckpt = store.save(8, adapter, {})
    _, prefix = fsspec.core.url_to_fs(ckpt.uri)
    weights = Path(prefix) / "nested/weights"
    weights.unlink()
    weights.symlink_to(adapter / "nested/weights")
    with pytest.raises(CheckpointCorruptError):
        store.verify(ckpt)
    assert store.latest_good() is None


@pytest.mark.parametrize("target", ["_SUCCESS", "weights"])
def test_truncated_publication_cannot_prune_previous_checkpoint(adapter, target):
    class TruncatingStorage(MemoryFileSystem):
        protocol = "truncating"
        truncate = False

        def pipe_file(self, path, value, **options):
            if path.endswith("_SUCCESS") and self.truncate:
                if target == "weights":
                    super().pipe_file(path.removesuffix("_SUCCESS") + "nested/weights", b"a")
                else:
                    value = value[:1]
            return super().pipe_file(path, value, **options)

    fsspec.register_implementation("truncating", TruncatingStorage, clobber=True)
    store = CheckpointStore(StoreSettings(f"truncating://{uuid4().hex}", keep_last=1))
    previous = store.save(3, adapter, {})
    TruncatingStorage.truncate = True
    with pytest.raises(CheckpointCorruptError):
        store.save(3, adapter, {})
    assert store.latest_good() == previous


def test_adapter_larger_than_memory_transfer_limit(adapter, tmp_path):
    class BoundedStorage(MemoryFileSystem):
        protocol = "bounded"

        def pipe_file(self, path, value, **options):
            if len(value) > 2**20:
                raise ValueError("object requires a streaming upload")
            return super().pipe_file(path, value, **options)

        def cat_file(self, path, **options):
            if self.size(path) > 2**20:
                raise ValueError("object requires a streaming download")
            return super().cat_file(path, **options)

    fsspec.register_implementation("bounded", BoundedStorage)
    store = CheckpointStore(StoreSettings(f"bounded://{uuid4().hex}"))
    payload = b"x" * (2**20 + 3)
    (adapter / "nested/weights").write_bytes(payload)
    saved = store.save(3, adapter, {})
    store.restore(saved, tmp_path / "restored")
    assert (tmp_path / "restored/nested/weights").read_bytes() == payload
