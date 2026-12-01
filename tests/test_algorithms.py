"""정합성 테스트:  python -m pytest tests  또는  python tests/test_algorithms.py"""
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithms import BloomFilter, CountMinSketch, HyperLogLog, ReservoirL, ReservoirR  # noqa: E402


def test_bloom_no_false_negative_and_fpr():
    bf = BloomFilter.optimal(20_000, 0.01)
    keys = [f"in{i}".encode() for i in range(20_000)]
    for k in keys:
        bf.add(k)
    assert all(k in bf for k in keys)                       # False Negative = 0
    fp = sum(f"out{i}".encode() in bf for i in range(50_000)) / 50_000
    assert 0.005 < fp < 0.02, fp                            # 목표 1% 근처


def test_cms_never_underestimates_and_cu_tighter():
    rng = random.Random(1)
    data = [str(int(rng.paretovariate(1.1))).encode() for _ in range(50_000)]
    true = Counter(data)
    cms, cu = CountMinSketch(200, 3), CountMinSketch(200, 3, conservative=True)
    for x in data:
        cms.add(x)
        cu.add(x)
    for k, v in true.items():
        assert cms.estimate(k) >= v and cu.estimate(k) >= v   # 항상 과대추정
        assert cu.estimate(k) <= cms.estimate(k)              # CU가 더 정확(또는 같음)


def test_hll_within_3_sigma():
    for p in (10, 14):
        h = HyperLogLog(p)
        n = 200_000
        for i in range(n):
            h.add(f"x{i}".encode())
        assert abs(h.count() - n) / n < 3 * h.std_error, (p, h.count())


def test_hll_small_range():
    h = HyperLogLog(12)
    for i in range(100):
        h.add(str(i).encode())
    assert abs(h.count() - 100) < 5


def _inclusion(cls, n=60, k=6, trials=30_000):
    cnt = Counter()
    for t in range(trials):
        r = cls(k, seed=t)
        for i in range(n):
            r.add(i)
        assert len(r.sample) == k and len(set(r.sample)) == k
        cnt.update(r.sample)
    exp = trials * k / n
    chi2 = sum((cnt[i] - exp) ** 2 / exp for i in range(n))
    return chi2


def test_reservoir_uniform():
    # 자유도 59, 유의수준 0.001 임계값 ≈ 99.6
    assert _inclusion(ReservoirR) < 99.6
    assert _inclusion(ReservoirL) < 99.6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
