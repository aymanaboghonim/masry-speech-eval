"""Regression test for the streaming checkpoint loader (CPU only, tiny module)."""

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from masry_eval.lowmem import _stream_load_, iter_safetensors_uncached


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(3, 2)
        self.audio_vae = torch.nn.Linear(2, 2)
        self.register_buffer("buf", torch.zeros(4))


def test_stream_load_matches_load_state_dict(tmp_path):
    src = Tiny()
    ckpt = {k: v.clone() for k, v in src.state_dict().items()}
    ckpt["unknown.key"] = torch.ones(1)  # ignored, like strict=False
    ckpt["buf"] = torch.arange(4.0)
    save_file(ckpt, str(tmp_path / "m.safetensors"))
    vae = {"weight": torch.full((2, 2), 7.0), "bias": torch.zeros(2)}  # overrides ckpt

    ref = Tiny()
    ref.load_state_dict({**ckpt, **{f"audio_vae.{k}": v for k, v in vae.items()}}, strict=False)
    got = Tiny()
    _stream_load_(got, str(tmp_path / "m.safetensors"), vae)

    for (k, a), (_, b) in zip(ref.state_dict().items(), got.state_dict().items(), strict=True):
        assert torch.equal(a, b), k


def test_stream_load_shape_mismatch_raises(tmp_path):
    save_file({"lin.weight": torch.zeros(5, 5)}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(RuntimeError, match="size mismatch"):
        _stream_load_(Tiny(), str(tmp_path / "bad.safetensors"), {})


def test_uncached_reader_matches_safe_open(tmp_path):
    p = str(tmp_path / "t.safetensors")
    tensors = {
        "a": torch.randn(3, 4).to(torch.bfloat16),
        "b": torch.arange(5, dtype=torch.int64),
        "c": torch.randn(2, 2, 2),
        "empty": torch.zeros(0),
    }
    save_file(tensors, p, metadata={"format": "pt"})
    got = dict(iter_safetensors_uncached(p))
    with safe_open(p, framework="pt") as f:
        assert set(got) == set(f.keys())  # noqa: SIM118 - safe_open is not iterable
        for k in got:
            ref = f.get_tensor(k)
            assert got[k].dtype == ref.dtype and torch.equal(got[k], ref), k
