"""실험: Ground Truth 계산, 정확도·메모리·처리시간 측정, 파라미터 비교.

    python src/experiments.py            # 결과가 있으면 재사용(캐시)
    FORCE_RERUN=1 python src/experiments.py

- 본 실험(main): 파일을 한 줄씩 읽는 '진짜 스트리밍' 방식으로 처리하며 시간을 잰다.
- 파라미터 비교(sweep): 수십 개 설정을 반복해야 하므로 키 시퀀스를 한 번 만들어 재사용하고,
  알고리즘 클래스는 본 실험과 동일한 것을 쓴다(알고리즘 비용만 비교).
"""
import gc
import json
import math
import os
import platform
import random
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithms import BloomFilter, CountMinSketch, HyperLogLog, ReservoirL, ReservoirR  # noqa: E402
from stream import ROOT, events, movie_key, pair_key, user_day_key, user_key  # noqa: E402

import mmh3  # noqa: E402

TAB = ROOT / "outputs" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
FORCE = os.environ.get("FORCE_RERUN") == "1"
SEED = 42
N_NEG = 200_000

# 본 실험 기본 파라미터
BF_P = 0.01                      # Bloom: 목표 FPR 1% → m, k 자동 결정
CMS_EPS, CMS_DELTA = 0.001, 0.01  # CMS: w = ⌈e/ε⌉ = 2719, d = ⌈ln(1/δ)⌉ = 5
HLL_P = 12                       # HLL: m = 4096 레지스터 (표준오차 1.63%)
RS_K = 10_000                    # Reservoir: k = 10,000


def cached(name):
    def deco(fn):
        def wrap(*a, **kw):
            path = TAB / name
            if path.exists() and not FORCE:
                print(f"[cache] {name}")
                return json.load(open(path)) if name.endswith(".json") else pd.read_csv(path)
            t = time.perf_counter()
            res = fn(*a, **kw)
            if name.endswith(".json"):
                json.dump(res, open(path, "w"), ensure_ascii=False, indent=2)
            else:
                res.to_csv(path, index=False)
            print(f"[done] {name} ({time.perf_counter() - t:.0f}s)")
            return res
        return wrap
    return deco


def traced(fn):
    """fn 을 두 번 실행: ① 그대로 실행해 결과·시간 측정  ② tracemalloc 으로 Python 힙 최대 사용량(bytes) 측정.
    tracemalloc 은 실행을 크게 느리게 하므로 시간 측정과 분리한다."""
    gc.collect()
    res = fn()
    gc.collect()
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    return res, peak


# ---------------------------------------------------------------------------
# 0. 실험 환경 · 데이터 통계 · Ground Truth
# ---------------------------------------------------------------------------
@cached("env_data.json")
def env_and_data():
    t0 = time.perf_counter()
    n = 0
    for _ in events():
        n += 1
    t_parse = time.perf_counter() - t0

    users, movies, ud = set(), Counter(), set()
    ratings = Counter()
    months = Counter()
    tmin, tmax = None, None
    for u, m, r, t in events():
        users.add(u)
        movies[m] += 1
        ud.add((u, t // 86400))
        ratings[r] += 1
        months[time.strftime("%Y-%m", time.gmtime(t))] += 1
        tmin = t if tmin is None else min(tmin, t)
        tmax = t if tmax is None else max(tmax, t)
    freq = sorted(movies.values(), reverse=True)
    top1 = sum(freq[: max(1, len(freq) // 100)]) / n
    top10 = sum(freq[: len(freq) // 10]) / n
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), platform.processor()),
        "cpu_count": os.cpu_count(), "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "mmh3": mmh3.__version__ if hasattr(mmh3, "__version__") else "5.x", "numpy": np.__version__, "pandas": pd.__version__,
        "file_mb": round((ROOT / "data" / "ratings_stream.dat").stat().st_size / 1e6, 1),
        "n_events": n, "parse_sec": t_parse, "parse_throughput": n / t_parse,
        "n_users": len(users), "n_movies": len(movies), "n_pairs": n, "n_user_days": len(ud),
        "t_min": time.strftime("%Y-%m-%d", time.gmtime(tmin)), "t_max": time.strftime("%Y-%m-%d", time.gmtime(tmax)),
        "ratings": {int(k): v for k, v in sorted(ratings.items())},
        "months": dict(sorted(months.items())),
        "movie_freq_sorted": freq, "movie_max": freq[0], "movie_median": float(np.median(freq)),
        "top1pct_share": top1, "top10pct_share": top10,
    }


def baseline_time(key_fn):
    """파일 읽기 + 파싱 + 키 생성까지만 수행한 시간 (알고리즘 시간 = 전체 - 이 값)."""
    t = time.perf_counter()
    for u, m, r, ts in events():
        key_fn(u, m, r, ts)
    return time.perf_counter() - t


# ---------------------------------------------------------------------------
# 1. 본 실험 — 진짜 스트리밍 처리
# ---------------------------------------------------------------------------
def negative_pairs(n_users, n_movies_ids, truth_contains, k=N_NEG, seed=SEED):
    """실제로 존재하지 않는 (user, movie) 쌍 k개 — FPR 측정용 질의."""
    rng = random.Random(seed)
    out = []
    while len(out) < k:
        u = rng.randint(1, n_users)
        m = rng.choice(n_movies_ids)
        if not truth_contains(u, m):
            out.append(pair_key(u, m))
    return out


@cached("main_bloom.json")
def main_bloom():
    N = 1_000_209
    base = baseline_time(lambda u, m, r, t: pair_key(u, m))

    # Ground Truth: Python set
    def build_set():
        s = set()
        t = time.perf_counter()
        for u, m, r, ts in events():
            s.add(pair_key(u, m))
        return s, time.perf_counter() - t
    (truth, t_set), set_peak = traced(build_set)

    def build_bf():
        bf = BloomFilter.optimal(N, BF_P, seed=SEED)
        t = time.perf_counter()
        for u, m, r, ts in events():
            bf.add(pair_key(u, m))
        return bf, time.perf_counter() - t
    (bf, t_bf), bf_peak = traced(build_bf)

    movie_ids = sorted({int(k.split(b":")[1]) for k in truth})
    neg = negative_pairs(6040, movie_ids, lambda u, m: pair_key(u, m) in truth)
    # 질의 시간 / FPR
    t = time.perf_counter()
    fp = sum(1 for q in neg if q in bf)
    t_q_bf = time.perf_counter() - t
    t = time.perf_counter()
    fp_set = sum(1 for q in neg if q in truth)
    t_q_set = time.perf_counter() - t
    # False Negative (모든 양성 질의)
    fn = sum(1 for k in truth if k not in bf)
    return {
        "m_bits": bf.m, "k": bf.k, "n": N, "bits_per_elem": bf.m / N,
        "fpr": fp / len(neg), "fpr_theory": bf.theoretical_fpr(), "fp": fp, "n_neg": len(neg),
        "fn": fn, "fill_ratio": bf.fill_ratio(), "fpr_set": fp_set / len(neg),
        "mem_bf_struct": bf.memory_bytes(), "mem_bf_peak": bf_peak, "mem_set_peak": set_peak,
        "t_bf_total": t_bf, "t_set_total": t_set, "t_base": base,
        "t_query_bf": t_q_bf, "t_query_set": t_q_set,
    }


@cached("main_cms.json")
def main_cms():
    base = baseline_time(lambda u, m, r, t: movie_key(m))

    def build_dict():
        c = {}
        t = time.perf_counter()
        for u, m, r, ts in events():
            k = movie_key(m)
            c[k] = c.get(k, 0) + 1
        return c, time.perf_counter() - t
    (truth, t_dict), dict_peak = traced(build_dict)

    out = {"t_base": base, "t_dict_total": t_dict, "mem_dict_peak": dict_peak, "n_keys": len(truth)}
    for cu in (False, True):
        def build():
            cms = CountMinSketch.from_error(CMS_EPS, CMS_DELTA, conservative=cu, seed=SEED)
            t = time.perf_counter()
            for u, m, r, ts in events():
                cms.add(movie_key(m))
            return cms, time.perf_counter() - t
        (cms, t_c), peak = traced(build)
        rows = []
        for k, v in truth.items():
            e = cms.estimate(k)
            rows.append((int(k), v, e))
        df = pd.DataFrame(rows, columns=["movie", "true", "est"])
        df["abs_err"] = df.est - df.true
        df["rel_err"] = df.abs_err / df.true
        df.to_csv(TAB / f"cms_movie_estimates_{'cu' if cu else 'std'}.csv", index=False)
        N = cms.N
        top = df.nlargest(100, "true")
        tail = df[df.true <= df.true.quantile(0.5)]
        true_top10 = set(df.nlargest(10, "true").movie)
        est_top10 = set(df.nlargest(10, "est").movie)
        tag = "cu" if cu else "std"
        out.update({
            f"{tag}_w": cms.w, f"{tag}_d": cms.d, f"{tag}_eps": cms.epsilon, f"{tag}_delta": cms.delta,
            f"{tag}_bound": cms.epsilon * N,
            f"{tag}_mae": df.abs_err.mean(), f"{tag}_max_err": int(df.abs_err.max()),
            f"{tag}_mre": df.rel_err.mean(), f"{tag}_mre_top100": top.rel_err.mean(),
            f"{tag}_mre_tail50": tail.rel_err.mean(), f"{tag}_within_bound": (df.abs_err <= cms.epsilon * N).mean(),
            f"{tag}_exact_ratio": (df.abs_err == 0).mean(), f"{tag}_top10_overlap": len(true_top10 & est_top10),
            f"{tag}_mem_struct": cms.memory_bytes(), f"{tag}_mem_peak": peak, f"{tag}_t_total": t_c,
        })
    return out


@cached("main_hll.json")
def main_hll():
    targets = {"users": lambda u, m, t: user_key(u), "movies": lambda u, m, t: movie_key(m),
               "user_days": lambda u, m, t: user_day_key(u, t), "pairs": lambda u, m, t: pair_key(u, m)}
    base = baseline_time(lambda u, m, r, t: pair_key(u, m))
    # 시간 측정: pairs 대상 HLL 단독
    def build():
        h = HyperLogLog(HLL_P, seed=SEED)
        t = time.perf_counter()
        for u, m, r, ts in events():
            h.add(pair_key(u, m))
        return h, time.perf_counter() - t
    (h_pairs, t_h), h_peak = traced(build)

    def build_exact():
        s = set()
        t = time.perf_counter()
        for u, m, r, ts in events():
            s.add(pair_key(u, m))
        return len(s), time.perf_counter() - t
    (true_pairs, t_exact), exact_peak = traced(build_exact)

    # 정확도: 4개 대상 + 스트림 진행에 따른 추정 추이
    hs = {k: HyperLogLog(HLL_P, seed=SEED) for k in targets}
    sets = {k: set() for k in targets}
    trace = []
    for i, (u, m, r, ts) in enumerate(events(), 1):
        for name, fn in targets.items():
            key = fn(u, m, ts)
            hs[name].add(key)
            if name != "pairs":
                sets[name].add(key)
        if i % 20_000 == 0 or i == 1_000_209:
            trace.append({"i": i, "true_pairs": i, "est_pairs": hs["pairs"].count(),
                          "true_ud": len(sets["user_days"]), "est_ud": hs["user_days"].count()})
    true = {k: len(v) for k, v in sets.items()}
    true["pairs"] = true_pairs
    pd.DataFrame(trace).to_csv(TAB / "hll_trace.csv", index=False)
    acc = {k: {"true": true[k], "est": hs[k].count(), "rel_err": (hs[k].count() - true[k]) / true[k],
               "raw": hs[k].raw_estimate()} for k in targets}
    return {"p": HLL_P, "m": 1 << HLL_P, "std_error": 1.04 / math.sqrt(1 << HLL_P), "acc": acc,
            "mem_struct": h_pairs.memory_bytes(), "mem_peak": h_peak, "mem_exact_peak": exact_peak,
            "t_total": t_h, "t_exact_total": t_exact, "t_base": base}


@cached("main_reservoir.json")
def main_reservoir():
    base = baseline_time(lambda u, m, r, t: (r,))
    true = Counter()
    for u, m, r, t in events():
        true[r] += 1
    N = sum(true.values())
    true_p = np.array([true[r] / N for r in range(1, 6)])
    true_mean = sum(r * c for r, c in true.items()) / N

    def full_storage():
        lst = []
        t = time.perf_counter()
        for ev in events():
            lst.append(ev)
        return len(lst), time.perf_counter() - t
    (_, t_full), full_peak = traced(full_storage)

    out = {"k": RS_K, "true_p": true_p.tolist(), "true_mean": true_mean, "t_base": base,
           "mem_full_peak": full_peak, "t_full_total": t_full}
    for name, cls in (("R", ReservoirR), ("L", ReservoirL)):
        def run():
            rs = cls(RS_K, seed=SEED)
            t = time.perf_counter()
            for i, ev in enumerate(events()):
                rs.add((i, ev[2]))
            return rs, time.perf_counter() - t
        (rs, t_r), peak = traced(run)
        c = Counter(r for _, r in rs.sample)
        p = np.array([c[r] / RS_K for r in range(1, 6)])
        pos = np.array([i for i, _ in rs.sample])
        hist, _ = np.histogram(pos, bins=10, range=(0, N))
        exp = RS_K / 10
        out.update({f"{name}_t_total": t_r, f"{name}_mem_peak": peak,
                    f"{name}_tvd": 0.5 * np.abs(p - true_p).sum(), f"{name}_p": p.tolist(),
                    f"{name}_mean": float(np.mean([r for _, r in rs.sample])),
                    f"{name}_pos_hist": hist.tolist(), f"{name}_pos_chi2": float(((hist - exp) ** 2 / exp).sum())})
    return out


# ---------------------------------------------------------------------------
# 2. 파라미터 비교 실험
# ---------------------------------------------------------------------------
def load_keys():
    pairs, movies, ratings, users, uds = [], [], [], [], []
    for u, m, r, t in events():
        pairs.append(pair_key(u, m))
        movies.append(movie_key(m))
        ratings.append(r)
        users.append(user_key(u))
        uds.append(user_day_key(u, t))
    return pairs, movies, ratings, users, uds


@cached("sweep_bloom.csv")
def sweep_bloom(pairs, neg):
    n = len(pairs)
    rows = []
    for bpe in [2, 4, 6, 8, 10, 12, 16]:
        for k in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]:
            bf = BloomFilter(bpe * n, k, seed=SEED)
            t = time.perf_counter()
            add = bf.add
            for x in pairs:
                add(x)
            t_add = time.perf_counter() - t
            t = time.perf_counter()
            fp = sum(1 for q in neg if q in bf)
            t_q = time.perf_counter() - t
            rows.append({"bits_per_elem": bpe, "k": k, "m_bits": bf.m, "mem_bytes": bf.memory_bytes(),
                         "fpr": fp / len(neg), "fpr_theory": bf.theoretical_fpr(),
                         "fill_ratio": bf.fill_ratio(), "t_add": t_add, "add_per_sec": n / t_add,
                         "t_query": t_q, "query_per_sec": len(neg) / t_q})
            print(f"  bloom bpe={bpe:<2} k={k:<2} fpr={fp/len(neg):.5f} theory={bf.theoretical_fpr():.5f} {t_add:.1f}s", flush=True)
    return pd.DataFrame(rows)


@cached("sweep_cms.csv")
def sweep_cms(movies):
    truth = Counter(movies)
    keys = list(truth)
    tv = np.array([truth[k] for k in keys])
    N = len(movies)
    order = np.argsort(-tv)
    top = order[:100]
    tail = np.where(tv <= np.median(tv))[0]
    rows = []
    for cu in (False, True):
        for w in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
            for d in [1, 2, 3, 4, 6, 8]:
                cms = CountMinSketch(w, d, conservative=cu, seed=SEED)
                t = time.perf_counter()
                add = cms.add
                for x in movies:
                    add(x)
                t_add = time.perf_counter() - t
                est = np.array([cms.estimate(k) for k in keys])
                err = est - tv
                rows.append({"conservative": cu, "w": w, "d": d, "mem_bytes": cms.memory_bytes(),
                             "eps": cms.epsilon, "delta": cms.delta, "bound": cms.epsilon * N,
                             "mae": err.mean(), "max_err": int(err.max()), "mre": (err / tv).mean(),
                             "mre_top100": (err[top] / tv[top]).mean(), "mre_tail": (err[tail] / tv[tail]).mean(),
                             "within_bound": (err <= cms.epsilon * N).mean(), "exact_ratio": (err == 0).mean(),
                             "top10_overlap": len(set(order[:10]) & set(np.argsort(-est)[:10])),
                             "t_add": t_add, "add_per_sec": N / t_add})
                print(f"  cms cu={cu} w={w:<5} d={d} mae={err.mean():8.1f} mre={(err/tv).mean():.4f} {t_add:.1f}s", flush=True)
    return pd.DataFrame(rows)


@cached("sweep_hll.csv")
def sweep_hll(targets, seeds=(0, 1, 2, 3, 4)):
    """같은 해시값으로 p=4..16 레지스터를 동시에 갱신 (해시 seed 5개 반복)."""
    ps = list(range(4, 17))
    true = {name: len(set(keys)) for name, keys in targets.items()}
    rows = []
    for s in seeds:
        for name, keys in targets.items():
            hs = {p: HyperLogLog(p, seed=s) for p in ps}
            t0 = time.perf_counter()
            hashes = [mmh3.hash64(k, s, signed=False)[0] for k in keys]
            t_hash = time.perf_counter() - t0
            for p in ps:
                h = hs[p]
                t = time.perf_counter()
                upd = h.add_hash
                for x in hashes:
                    upd(x)
                t_upd = time.perf_counter() - t
                est, raw = h.count(), h.count(small_range_correction=False)
                rows.append({"seed": s, "target": name, "true": true[name], "p": p, "m": h.m,
                             "mem_bytes": h.memory_bytes(), "est": est, "est_no_lc": raw,
                             "rel_err": (est - true[name]) / true[name],
                             "rel_err_no_lc": (raw - true[name]) / true[name], "std_error": h.std_error,
                             "t_add": t_hash + t_upd, "add_per_sec": len(keys) / (t_hash + t_upd)})
            print(f"  hll seed={s} {name} done", flush=True)
    return pd.DataFrame(rows)


@cached("sweep_reservoir.csv")
def sweep_reservoir(ratings, n_seeds=10):
    N = len(ratings)
    true = Counter(ratings)
    true_p = np.array([true[r] / N for r in range(1, 6)])
    true_mean = sum(r * c for r, c in true.items()) / N
    items = list(enumerate(ratings))
    rows = []
    for k in [100, 1_000, 10_000, 100_000]:
        for name, cls in (("R", ReservoirR), ("L", ReservoirL)):
            for s in range(n_seeds):
                rs = cls(k, seed=s)
                t = time.perf_counter()
                add = rs.add
                for it in items:
                    add(it)
                dt = time.perf_counter() - t
                c = Counter(r for _, r in rs.sample)
                p = np.array([c[r] / k for r in range(1, 6)])
                pos = np.array([i for i, _ in rs.sample])
                hist, _ = np.histogram(pos, bins=10, range=(0, N))
                rows.append({"algo": name, "k": k, "seed": s, "tvd": 0.5 * np.abs(p - true_p).sum(),
                             "mean_err": abs(np.mean([r for _, r in rs.sample]) - true_mean),
                             "pos_mean_rel": pos.mean() / (N - 1), "pos_chi2": float(((hist - k / 10) ** 2 / (k / 10)).sum()),
                             "t_total": dt, "per_sec": N / dt, "mem_items": k})
            print(f"  reservoir k={k} {name} done", flush=True)
    return pd.DataFrame(rows)


def run():
    env = env_and_data()
    print("data:", {k: env[k] for k in ["n_events", "n_users", "n_movies", "n_user_days"]})
    main_bloom()
    main_cms()
    main_hll()
    main_reservoir()

    need = [not (TAB / f).exists() or FORCE for f in
            ["sweep_bloom.csv", "sweep_cms.csv", "sweep_hll.csv", "sweep_reservoir.csv"]]
    if any(need):
        pairs, movies, ratings, users, uds = load_keys()
        truth = set(pairs)
        movie_ids = sorted({int(m) for m in movies})
        neg = negative_pairs(6040, movie_ids, lambda u, m: pair_key(u, m) in truth)
        sweep_bloom(pairs, neg)
        sweep_cms(movies)
        sweep_hll({"users": users, "movies": movies, "user_days": uds, "pairs": pairs})
        sweep_reservoir(ratings)


if __name__ == "__main__":
    run()
