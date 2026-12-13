import numpy as np
import pytest

from masry_eval.jobs import item_seed, plan_jobs
from masry_eval.metrics import (
    best_variant,
    bootstrap_ci,
    cer,
    edit_distance,
    english_token_recall,
    paired_test,
    rate,
    wer,
)
from masry_eval.textnorm import latin_tokens, normalize


def test_normalize_letters_digits_punct():
    assert normalize("إِنَّ الدُّنيا ٣.٥٪، يا جماعة!") == "ان الدنيا 3 5 يا جماعه"
    assert normalize("مستشفى") == normalize("مستشفي")
    assert normalize("و قال") == "وقال"
    assert normalize("الـ Meeting") == "ال meeting"


def test_edit_distance_and_rates():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1
    assert rate(cer("ابت", "ابت")) == 0.0
    assert rate(wer("واحد اتنين تلاتة", "واحد تلاتة")) == pytest.approx(1 / 3)
    assert rate((0, 0)) == 0.0 and rate((2, 0)) == 1.0


def test_best_variant_exact_and_cer():
    v = ["تلاتة ونص في المية", "تلاتة فاصلة خمسة في المية"]
    r = best_variant("تلاته و نص في الميه", v)
    assert r["exact_match"] and r["best_cer"] == 0.0 and r["best_variant"] == 0
    r = best_variant("تلاتة فاصل خمسة في المية", v)
    assert not r["exact_match"] and r["best_variant"] == 1 and 0 < r["best_cer"] < 0.1


def test_english_tokens():
    assert latin_tokens("الـ API بترجع error 500") == ["api", "error"]
    assert english_token_recall("الـ Deadline بتاع الـ sprint", "the deadline بتاع") == (1, 2)


def test_bootstrap_and_paired():
    x = np.arange(100, dtype=float)
    m, lo, hi = bootstrap_ci(x, seed=1)
    assert m == pytest.approx(49.5) and lo < m < hi
    p = paired_test(x + 1, x, seed=1)
    assert p["mean_diff"] == pytest.approx(1.0) and p["wilcoxon_p"] < 1e-6


def test_plan_jobs_assignment_and_conditions(tmp_path):
    import soundfile as sf

    refs = []
    for i, g in enumerate(["male", "female", "male"]):
        p = tmp_path / f"r{i}.wav"
        sf.write(p, np.random.default_rng(i).standard_normal(16000 * 5) * 0.1, 16000)
        refs.append({"id": f"r{i}", "path": str(p), "text": f"t{i}", "gender": g})
    manifest = [{"id": f"x{i}", "source": "s", "text": f"txt{i}"} for i in range(4)]
    manifest += [
        {
            "id": "x1__ref_2s",
            "source": "clone_condition",
            "text": "txt1",
            "text_id": "x1",
            "condition": "ref_2s",
            "ref_seconds": 2.0,
        },
        {
            "id": "x0__noisy",
            "source": "clone_condition",
            "text": "txt0",
            "text_id": "x0",
            "condition": "noisy_ref_10db",
            "snr_db": 10,
        },
        {
            "id": "x0__xg",
            "source": "clone_condition",
            "text": "txt0",
            "text_id": "x0",
            "condition": "cross_gender",
            "cross_gender": True,
        },
    ]
    jobs = {j.id: j for j in plan_jobs(manifest, refs, 7, tmp_path / "d")}
    assert [jobs[f"x{i}"].ref_id for i in range(4)] == ["r0", "r1", "r2", "r0"]
    assert jobs["x1__ref_2s"].ref_id == "r1"
    assert sf.info(jobs["x1__ref_2s"].ref_path).duration == pytest.approx(2.0)
    noisy, _ = sf.read(jobs["x0__noisy"].ref_path)
    clean, _ = sf.read(refs[0]["path"])
    snr = 10 * np.log10(np.mean(clean**2) / np.mean((noisy - clean) ** 2))
    assert snr == pytest.approx(10, abs=0.3)
    assert jobs["x0__xg"].ref_id == "r1"  # the only female reference
    assert jobs["x0"].seed == item_seed(7, "x0") != jobs["x1"].seed
