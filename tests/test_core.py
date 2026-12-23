"""The Rust core: file format compatibility, transactions, scans, edition guard."""

import json
import os

import numpy as np
import pytest

from othys import _core
from othys.store import ShardStore

DTYPES = [("F32", np.float32), ("F64", np.float64), ("F16", np.float16), ("I64", np.int64),
          ("I32", np.int32), ("I16", np.int16), ("I8", np.int8), ("U8", np.uint8)]


def test_core_files_match_the_reference_safetensors_library(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(0)
    arrays = {f"t_{code}": (rng.standard_normal((3, 5)) * 50).astype(dt) for code, dt in DTYPES}
    arrays["scalar"] = np.array(2.5, dtype=np.float32)
    arrays["empty"] = np.zeros((0, 4), dtype=np.float32)
    code_of = {np.dtype(dt): code for code, dt in DTYPES}

    ours = tmp_path / "ours.safetensors"
    _core.save(str(ours), [(k, code_of[v.dtype], list(v.shape), np.ascontiguousarray(v).reshape(-1).view(np.uint8))
                           for k, v in arrays.items()], json.dumps({"format": "pt"}))
    back = st.load_file(str(ours))                     # reference reader on our file
    for k, v in arrays.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape and np.array_equal(back[k], v)

    ref = tmp_path / "ref.safetensors"
    st.save_file(arrays, str(ref), metadata={"format": "pt"})
    meta, items = _core.load(str(ref))                 # our reader on a reference file
    assert json.loads(meta) == {"format": "pt"}
    got = {n: np.frombuffer(b, dtype=dict(DTYPES)[d]).reshape(s) if len(b) else np.zeros(s, dict(DTYPES)[d])
           for n, d, s, b in items}
    for k, v in arrays.items():
        assert np.array_equal(got[k], v)


def test_torch_round_trip_every_dtype(tmp_path):
    torch = pytest.importorskip("torch")
    from othys.pt.store import TorchShardStore
    store = TorchShardStore(tmp_path / "m", create=True)
    flat = {
        "f32": torch.randn(4, 3), "bf16": torch.randn(7).to(torch.bfloat16), "f16": torch.randn(2, 2).half(),
        "i64": torch.arange(5), "bool": torch.tensor([True, False, True]), "scalar": torch.tensor(3.0),
        "empty": torch.zeros(0, 3), "strided": torch.randn(6, 4).t(),
    }
    store.save_direct("blk", flat)
    store.write_manifest()
    back = TorchShardStore(tmp_path / "m").load("blk")
    for k, v in flat.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape and torch.equal(back[k], v), k
    back["f32"] += 1                                   # loaded tensors are writable
    pytest.importorskip("safetensors.torch").load_file(str(tmp_path / "m/shards/blk.safetensors"))


def test_mlx_stream_writer_files_load_in_mlx(tmp_path):
    mx = pytest.importorskip("mlx.core")
    store = ShardStore(tmp_path / "m", create=True)
    a, b = mx.random.normal((64, 32)), mx.arange(10).astype(mx.int32)
    w = store.writer("blk", [("a", a.dtype, a.shape), ("b", b.dtype, b.shape)])
    with pytest.raises(ValueError):
        w.write("b", b)                                # out of order is refused by the core
    w.write("a", a)
    w.write("b", b)
    w.close()
    store.commit({"step": 1})
    back = ShardStore(tmp_path / "m").load("blk")
    assert mx.array_equal(back["a"], a).item() and mx.array_equal(back["b"], b).item()


def test_staged_shards_survive_a_crash_only_once_journalled(tmp_path):
    torch = pytest.importorskip("torch")
    from othys.pt.store import TorchShardStore
    root = tmp_path / "m"
    s = TorchShardStore(root, create=True)
    s.save_direct("blk", {"w": torch.zeros(3)})
    s.write_manifest()

    s = TorchShardStore(root)
    s.save("blk", {"w": torch.ones(3)})               # staged, never committed: "crash"
    s2 = TorchShardStore(root)
    assert s2.recovered == "rolled_back" and torch.equal(s2.load("blk")["w"], torch.zeros(3))

    s2.save("blk", {"w": torch.full((3,), 2.0)})
    s2.commit({"step": 5})
    s3 = TorchShardStore(root)
    assert s3.recovered == "clean" and s3.manifest["step"] == 5
    assert torch.equal(s3.load("blk")["w"], torch.full((3,), 2.0))


def test_scan_finds_nan_and_inf(tmp_path):
    torch = pytest.importorskip("torch")
    from othys.pt.store import TorchShardStore
    s = TorchShardStore(tmp_path / "m", create=True)
    s.save_direct("good", {"w": torch.randn(10)})
    s.save_direct("bad", {"w": torch.tensor([1.0, float("nan")]), "h": torch.tensor([float("inf")]).bfloat16(),
                          "ok": torch.zeros(2)})
    s.write_manifest()
    out = TorchShardStore(tmp_path / "m").scan()
    assert out["shards"] == 2 and sorted(out["non_finite"]) == ["bad:h", "bad:w"]


def test_corrupt_shard_is_an_error_not_garbage(tmp_path):
    p = tmp_path / "x.safetensors"
    p.write_bytes((10**9).to_bytes(8, "little"))
    with pytest.raises(ValueError):
        _core.load(str(p))


def test_prefetcher_accepts_work(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(os.urandom(1 << 20))
    pf = _core.Prefetcher(2)
    assert pf.submit(str(p))
    pf.submit(str(tmp_path / "missing"))              # a missing file is ignored, not fatal


@pytest.mark.parametrize("var", ["WORLD_SIZE", "OMPI_COMM_WORLD_SIZE"])
def test_refuses_to_run_as_one_of_several_processes(monkeypatch, var):
    from othys.edition import EditionError, check_single_device
    monkeypatch.setenv(var, "4")
    with pytest.raises(EditionError, match="Enterprise"):
        check_single_device()
    monkeypatch.setenv(var, "1")
    check_single_device()


def test_legacy_sundance_model_is_migrated(tmp_path):
    """A model folder made before the rename (sundance.json) opens as an Othys model."""
    from othys.store import LEGACY_MANIFEST, MANIFEST, ShardStore
    st = ShardStore(tmp_path / "m", create=True)
    st.commit({"step": 7})
    (tmp_path / "m" / MANIFEST).rename(tmp_path / "m" / LEGACY_MANIFEST)
    again = ShardStore(tmp_path / "m")
    assert again.manifest["step"] == 7
    assert (tmp_path / "m" / MANIFEST).exists() and not (tmp_path / "m" / LEGACY_MANIFEST).exists()
