import json

import numpy as np
import pytest
import soundfile as sf

from masry_eval.audio import crop_wav, save_wav, wav_stats
from masry_eval.loading import read_lora_config
from masry_eval.profiling import rtf


def test_save_and_crop_roundtrip(tmp_path):
    sr = 48000
    wav = 0.1 * np.sin(np.linspace(0, 2 * np.pi * 440 * 6, 6 * sr, dtype=np.float32))
    dur = save_wav(tmp_path / "x.wav", wav, sr)
    assert dur == pytest.approx(6.0)
    info = sf.info(tmp_path / "x.wav")
    assert info.samplerate == sr and info.channels == 1
    assert crop_wav(tmp_path / "x.wav", tmp_path / "y.wav", 4.0) == pytest.approx(4.0)
    assert crop_wav(tmp_path / "x.wav", tmp_path / "z.wav", 60.0) == pytest.approx(6.0)


def test_save_rejects_stereo(tmp_path):
    with pytest.raises(ValueError):
        save_wav(tmp_path / "s.wav", np.zeros((2, 100), dtype=np.float32), 16000)


def test_wav_stats_flags_problems():
    s = wav_stats(np.array([0.0, 1.0, -1.0, 0.5], dtype=np.float32))
    assert s["finite"] and s["peak"] == pytest.approx(1.0)
    assert s["clipped_fraction"] == pytest.approx(0.5)
    assert not wav_stats(np.array([np.nan, 0.1], dtype=np.float32))["finite"]


def test_rtf():
    assert rtf(2.0, 4.0) == pytest.approx(0.5)
    assert rtf(1.0, 0.0) is None


@pytest.mark.parametrize("nested", [True, False])
def test_read_lora_config_both_layouts(tmp_path, nested):
    inner = {"enable_lm": True, "enable_dit": True, "r": 32, "alpha": 32}
    payload = {"lora_config": inner, "base_model": "x"} if nested else inner
    (tmp_path / "lora_config.json").write_text(json.dumps(payload))
    assert read_lora_config(tmp_path) == inner
