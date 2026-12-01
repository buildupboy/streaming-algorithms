"""outputs/tables 의 실험 결과로 그림을 그린다.  python src/figures.py"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
    if name in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "figure.dpi": 110, "savefig.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})

BLUE, RED, GREEN, ORANGE, GRAY, PURPLE = "#2a6f97", "#c8553d", "#61a961", "#e0a030", "#9aa5b1", "#7b5ea7"
SEQ = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b", "#041d40"]


def J(name):
    return json.load(open(TAB / name))


def kb(x):
    return f"{x/1024:.0f} KB" if x < 1024 ** 2 else f"{x/1024**2:.1f} MB"


def fig_data():
    e = J("env_data.json")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    f = np.array(e["movie_freq_sorted"])
    ax[0].loglog(np.arange(1, len(f) + 1), f, color=BLUE, lw=1.6)
    ax[0].set_xlabel("영화 순위 (평점 수 기준)")
    ax[0].set_ylabel("평점 이벤트 수")
    ax[0].set_title(f"영화별 빈도 (Zipf형 편중, 최대 {f[0]:,} / 중앙값 {np.median(f):.0f})")
    r = e["ratings"]
    ax[1].bar(list(r.keys()), list(r.values()), color=BLUE)
    for x, v in r.items():
        ax[1].text(x, v, f"{v/e['n_events']*100:.1f}%", ha="center", va="bottom", fontsize=8)
    ax[1].set_title("평점(1~5) 분포")
    ax[1].set_xlabel("평점")
    mo = pd.Series(e["months"])
    ax[2].bar(range(len(mo)), mo.values, color=BLUE, width=0.9)
    ticks = [i for i, m in enumerate(mo.index) if m.endswith("-01") or i == 0]
    ax[2].set_xticks(ticks, [mo.index[i] for i in ticks], fontsize=8)
    ax[2].set_yscale("log")
    ax[2].set_title("월별 이벤트 수 (스트림 시간 흐름)")
    fig.tight_layout()
    fig.savefig(FIG / "01_data_overview.png")
    plt.close(fig)


def fig_bloom():
    d = pd.read_csv(TAB / "sweep_bloom.csv")
    mb = J("main_bloom.json")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ks = sorted(d.k.unique())
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))
    for c, k in zip(cols, ks):
        s = d[d.k == k].sort_values("bits_per_elem")
        ax[0].semilogy(s.bits_per_elem, s.fpr, marker="o", ms=3.5, color=c, label=f"k={k}", lw=1.3)
    opt = d.loc[d.groupby("bits_per_elem").fpr.idxmin()]
    xs = np.linspace(2, 16, 50)
    ax[0].semilogy(xs, [(0.5) ** (x * math.log(2)) for x in xs], "k--", lw=1, label="이론 최적 ≈ 0.6185^(m/n)")
    ax[0].set_xlabel("비트/원소 (m/n)")
    ax[0].set_ylabel("False Positive Rate (실측)")
    ax[0].set_title("① 메모리(m/n) ↑ → FPR 지수적 감소")
    ax[0].legend(fontsize=6.5, ncol=2)
    for c, bpe in zip([ORANGE, BLUE, RED], [4, 8, 12]):
        s = d[d.bits_per_elem == bpe].sort_values("k")
        ax[1].semilogy(s.k, s.fpr, marker="o", color=c, label=f"m/n={bpe} (실측)")
        ax[1].semilogy(s.k, s.fpr_theory, ls=":", color=c, lw=1)
        kopt = bpe * math.log(2)
        ax[1].axvline(kopt, color=c, ls="--", lw=0.8, alpha=0.6)
    ax[1].set_xlabel("해시 함수 개수 k")
    ax[1].set_ylabel("FPR")
    ax[1].set_title("② k는 많을수록 좋은가? → U자형 (점선 세로=최적 k=(m/n)ln2)")
    ax[1].legend(fontsize=8)
    s = d[d.bits_per_elem == 10].sort_values("k")
    ax[2].plot(s.k, s.add_per_sec / 1e3, marker="o", color=BLUE, label="삽입")
    ax[2].plot(s.k, s.query_per_sec / 1e3, marker="s", color=RED, label="질의(음성)")
    ax[2].set_xlabel("해시 함수 개수 k (m/n=10)")
    ax[2].set_ylabel("처리량 (천 건/초)")
    ax[2].set_title("③ k ↑ → 처리 속도 ↓")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "02_bloom_sweep.png")
    plt.close(fig)


def fig_cms():
    d = pd.read_csv(TAB / "sweep_cms.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    std = d[~d.conservative]
    ds = sorted(std.d.unique())
    cols = plt.cm.viridis(np.linspace(0.05, 0.9, len(ds)))
    for c, dd in zip(cols, ds):
        s = std[std.d == dd].sort_values("w")
        ax[0].loglog(s.w, s.mae, marker="o", ms=3.5, color=c, label=f"d={dd}")
    s = std[std.d == 4].sort_values("w")
    ax[0].loglog(s.w, s.bound, "k--", lw=1, label="보장 상한 εN = eN/w")
    ax[0].set_xlabel("width w")
    ax[0].set_ylabel("평균 절대오차 (건)")
    ax[0].set_title("① w ↑ → 오차 ∝ 1/w,  d는 1→3에서 효과 후 둔화")
    ax[0].legend(fontsize=7, ncol=2)
    for cu, ls in [(False, "-"), (True, "--")]:
        s = d[(d.conservative == cu) & (d.d == 4)].sort_values("w")
        lab = "Conservative" if cu else "Standard"
        ax[1].loglog(s.w, s.mre_top100 * 100, marker="o", ls=ls, color=RED, label=f"상위 100편 ({lab})")
        ax[1].loglog(s.w, s.mre_tail * 100, marker="s", ls=ls, color=BLUE, label=f"하위 50% ({lab})")
    ax[1].set_xlabel("width w (d=4)")
    ax[1].set_ylabel("평균 상대오차 (%)")
    ax[1].set_title("② 인기 항목은 정확, 드문 항목은 상대오차 큼")
    ax[1].legend(fontsize=7)
    for cu, c in [(False, BLUE), (True, ORANGE)]:
        s = d[(d.conservative == cu) & (d.w == 2048)].sort_values("d")
        ax[2].plot(s.d, s.add_per_sec / 1e3, marker="o", color=c, label="Conservative" if cu else "Standard")
    ax[2].set_xlabel("depth d (w=2048)")
    ax[2].set_ylabel("갱신 처리량 (천 건/초)")
    ax[2].set_title("③ d ↑ → 처리 속도 ↓ (해시·갱신 d회)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "03_cms_sweep.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, tag, title in [(ax[0], "std", "Standard"), (ax[1], "cu", "Conservative Update")]:
        e = pd.read_csv(TAB / f"cms_movie_estimates_{tag}.csv")
        a.scatter(e.true, e.est, s=5, alpha=0.5, color=BLUE)
        lim = [1, e.true.max() * 1.2]
        a.plot(lim, lim, "k--", lw=0.8)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("실제 빈도 (dict)")
        a.set_ylabel("CMS 추정 빈도")
        a.set_title(f"{title} (w=2719, d=5) — 정확히 맞춘 영화 {(e.abs_err == 0).mean()*100:.0f}%")
    fig.tight_layout()
    fig.savefig(FIG / "04_cms_scatter.png")
    plt.close(fig)


def fig_hll():
    d = pd.read_csv(TAB / "sweep_hll.csv")
    h = J("main_hll.json")
    names = {"movies": "영화 (3,706)", "users": "사용자 (6,040)", "user_days": "사용자-일 (22,814)",
             "pairs": "평가 쌍 (1,000,209)"}
    cols = {"movies": ORANGE, "users": GREEN, "user_days": PURPLE, "pairs": RED}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for t in ["movies", "users", "user_days", "pairs"]:
        g = d[d.target == t].groupby("m").rel_err.apply(lambda x: np.sqrt(np.mean(x ** 2)))
        ax[0].loglog(g.index, g.values * 100, marker="o", ms=3.5, color=cols[t], label=names[t])
    m = np.array(sorted(d.m.unique()))
    ax[0].loglog(m, 104 / np.sqrt(m), "k--", lw=1, label="이론 1.04/√m")
    ax[0].set_xlabel("레지스터 수 m = 2^p  (= 메모리 bytes)")
    ax[0].set_ylabel("RMS 상대오차 (%) — 해시 seed 5개")
    ax[0].set_title("① m을 4배 → 오차 1/2 (√m 법칙)")
    ax[0].legend(fontsize=7)
    for t, c in [("users", GREEN), ("pairs", RED)]:
        g1 = d[d.target == t].groupby("m").rel_err.apply(lambda x: np.mean(np.abs(x)))
        g2 = d[d.target == t].groupby("m").rel_err_no_lc.apply(lambda x: np.mean(np.abs(x)))
        ax[1].loglog(g1.index, g1.values * 100, marker="o", color=c, label=f"{names[t]} — 보정 O")
        ax[1].loglog(g2.index, g2.values * 100, marker="x", ls=":", color=c, label=f"{names[t]} — 보정 X(raw)")
    ax[1].set_xlabel("레지스터 수 m")
    ax[1].set_ylabel("평균 |상대오차| (%)")
    ax[1].set_title("② m이 n에 비해 크면 raw 추정 붕괴 → Linear Counting 필수")
    ax[1].legend(fontsize=7)
    tr = pd.read_csv(TAB / "hll_trace.csv")
    ax[2].plot(tr.i / 1e3, (tr.est_pairs - tr.true_pairs) / tr.true_pairs * 100, color=RED, label=names["pairs"])
    ax[2].plot(tr.i / 1e3, (tr.est_ud - tr.true_ud) / tr.true_ud * 100, color=PURPLE, label=names["user_days"])
    se = h["std_error"] * 100
    ax[2].axhspan(-2 * se, 2 * se, color=GRAY, alpha=0.2, label=f"±2σ ({2*se:.1f}%)")
    ax[2].set_xlabel("처리한 이벤트 수 (천 건)")
    ax[2].set_ylabel("상대오차 (%)")
    ax[2].set_title(f"③ 스트림 진행 중 추정 오차 (p={h['p']}, {h['m']} B)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "05_hll_sweep.png")
    plt.close(fig)


def fig_reservoir():
    d = pd.read_csv(TAB / "sweep_reservoir.csv")
    r = J("main_reservoir.json")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, c in [("R", BLUE), ("L", ORANGE)]:
        g = d[d.algo == a].groupby("k")
        ax[0].errorbar(g.tvd.mean().index * (1.05 if a == "L" else 1), g.tvd.mean() * 100, yerr=g.tvd.std() * 100,
                       marker="o", color=c, capsize=3, label=f"Algorithm {a}")
    ks = np.array([100, 1000, 10000, 100000])
    ax[0].plot(ks, 100 * np.sqrt(5 / (2 * np.pi * ks)) * 0.85, "k--", lw=0.8, label="∝ 1/√k")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("표본 크기 k")
    ax[0].set_ylabel("평점 분포 TVD (%)  — seed 10개")
    ax[0].set_title("① k ↑ → 표본 분포가 전체와 일치")
    ax[0].legend(fontsize=8)
    for a, c in [("R", BLUE), ("L", ORANGE)]:
        g = d[d.algo == a].groupby("k").per_sec.mean()
        ax[1].plot(g.index, g.values / 1e6, marker="o", color=c, label=f"Algorithm {a}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("표본 크기 k")
    ax[1].set_ylabel("처리량 (백만 건/초)")
    ax[1].set_title("② Algorithm L(건너뛰기)이 R보다 빠름")
    ax[1].legend(fontsize=8)
    w = 0.4
    x = np.arange(10)
    ax[2].bar(x - w / 2, r["R_pos_hist"], width=w, color=BLUE, label=f"R (χ²={r['R_pos_chi2']:.1f})")
    ax[2].bar(x + w / 2, r["L_pos_hist"], width=w, color=ORANGE, label=f"L (χ²={r['L_pos_chi2']:.1f})")
    ax[2].axhline(r["k"] / 10, color="k", ls="--", lw=0.8, label="균등 기대값")
    ax[2].set_xticks(x, [f"{i*10}~{i*10+10}%" for i in range(10)], rotation=40, fontsize=7)
    ax[2].set_xlabel("스트림 내 위치 (시간 구간)")
    ax[2].set_ylabel("표본 수 (k=10,000)")
    ax[2].set_title("③ 표본이 스트림 전 구간에서 고르게 뽑힘 (χ² 임계 16.9)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "06_reservoir_sweep.png")
    plt.close(fig)


def fig_tradeoff():
    """알고리즘별 메모리–정확도 곡선 + 정확한 자료구조 메모리 비교."""
    mb, mc, mh, mr = J("main_bloom.json"), J("main_cms.json"), J("main_hll.json"), J("main_reservoir.json")
    b = pd.read_csv(TAB / "sweep_bloom.csv")
    c = pd.read_csv(TAB / "sweep_cms.csv")
    h = pd.read_csv(TAB / "sweep_hll.csv")
    r = pd.read_csv(TAB / "sweep_reservoir.csv")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    bb = b.loc[b.groupby("bits_per_elem").fpr.idxmin()]
    ax[0].loglog(bb.mem_bytes, bb.fpr * 100, marker="o", color=BLUE, label="Bloom (k 최적)")
    ax[0].axvline(mb["mem_set_peak"], color=RED, ls="--")
    ax[0].text(mb["mem_set_peak"], ax[0].get_ylim()[1] * 0.5, f" set\n {kb(mb['mem_set_peak'])}\n FPR 0", color=RED, fontsize=8, va="top")
    ax[0].set_title("Bloom Filter: 메모리 vs FPR")
    ax[0].set_ylabel("FPR (%)")
    cc = c[(~c.conservative) & (c.d == 4)].sort_values("w")
    cu = c[(c.conservative) & (c.d == 4)].sort_values("w")
    ax[1].loglog(cc.mem_bytes, cc.mae, marker="o", color=BLUE, label="Standard d=4")
    ax[1].loglog(cu.mem_bytes, cu.mae, marker="o", color=ORANGE, label="Conservative d=4")
    ax[1].axvline(mc["mem_dict_peak"], color=RED, ls="--")
    ax[1].text(mc["mem_dict_peak"], cc.mae.max(), f" dict\n {kb(mc['mem_dict_peak'])}", color=RED, fontsize=8, va="top")
    ax[1].set_title("Count-Min Sketch: 메모리 vs 평균 절대오차")
    ax[1].set_ylabel("MAE (건)")
    ax[1].legend(fontsize=7)
    hp = h[h.target == "pairs"].groupby("mem_bytes").rel_err.apply(lambda x: np.sqrt(np.mean(x ** 2)))
    ax[2].loglog(hp.index, hp.values * 100, marker="o", color=BLUE, label="HLL (평가 쌍)")
    ax[2].axvline(mh["mem_exact_peak"], color=RED, ls="--")
    ax[2].text(mh["mem_exact_peak"], hp.max() * 100, f" set\n {kb(mh['mem_exact_peak'])}", color=RED, fontsize=8, va="top", ha="right")
    ax[2].set_title("HyperLogLog: 메모리 vs RMS 상대오차")
    ax[2].set_ylabel("상대오차 (%)")
    rr = r[r.algo == "L"].groupby("k").tvd.mean()
    item_bytes = mr["mem_full_peak"] / 1_000_209
    ax[3].loglog(rr.index * item_bytes, rr.values * 100, marker="o", color=BLUE, label="Reservoir L")
    ax[3].axvline(mr["mem_full_peak"], color=RED, ls="--")
    ax[3].text(mr["mem_full_peak"], rr.max() * 100, f" 전체 저장\n {kb(mr['mem_full_peak'])}", color=RED, fontsize=8, va="top", ha="right")
    ax[3].set_title("Reservoir: 메모리 vs 평점 분포 TVD")
    ax[3].set_ylabel("TVD (%)")
    from matplotlib.ticker import FuncFormatter
    for a in ax:
        a.set_xlabel("메모리 (bytes, log)")
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    fig.tight_layout()
    fig.savefig(FIG / "07_tradeoff.png")
    plt.close(fig)


def fig_main_summary():
    mb, mc, mh, mr = J("main_bloom.json"), J("main_cms.json"), J("main_hll.json"), J("main_reservoir.json")
    names = ["Bloom Filter", "Count-Min Sketch", "HyperLogLog", "Reservoir (L)"]
    stream_mem = [mb["mem_bf_peak"], mc["std_mem_peak"], mh["mem_peak"], mr["L_mem_peak"]]
    exact_mem = [mb["mem_set_peak"], mc["mem_dict_peak"], mh["mem_exact_peak"], mr["mem_full_peak"]]
    N = 1_000_209
    stream_tp = [N / mb["t_bf_total"], N / mc["std_t_total"], N / mh["t_total"], N / mr["L_t_total"]]
    exact_tp = [N / mb["t_set_total"], N / mc["t_dict_total"], N / mh["t_exact_total"], N / mr["t_full_total"]]
    base_tp = N / np.mean([mb["t_base"], mc["t_base"], mh["t_base"], mr["t_base"]])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(4)
    w = 0.38
    b1 = ax[0].bar(x - w / 2, stream_mem, w, color=BLUE, label="스트리밍 알고리즘")
    b2 = ax[0].bar(x + w / 2, exact_mem, w, color=RED, label="정확한 계산 (Ground Truth)")
    ax[0].set_yscale("log")
    ax[0].bar_label(b1, labels=[kb(v) for v in stream_mem], fontsize=7, padding=2)
    ax[0].bar_label(b2, labels=[kb(v) for v in exact_mem], fontsize=7, padding=2)
    ax[0].set_xticks(x, names, fontsize=9)
    ax[0].set_ylabel("Python 힙 최대 사용량 (bytes, log)")
    ax[0].set_title("메모리 사용량 (tracemalloc peak)")
    ax[0].legend(fontsize=8)
    b1 = ax[1].bar(x - w / 2, np.array(stream_tp) / 1e3, w, color=BLUE, label="스트리밍 알고리즘")
    b2 = ax[1].bar(x + w / 2, np.array(exact_tp) / 1e3, w, color=RED, label="정확한 계산")
    ax[1].axhline(base_tp / 1e3, color="k", ls="--", lw=0.8, label="읽기·파싱만 (평균)")
    ax[1].bar_label(b1, fmt="%.0f", fontsize=7, padding=2)
    ax[1].bar_label(b2, fmt="%.0f", fontsize=7, padding=2)
    ax[1].set_xticks(x, names, fontsize=9)
    ax[1].set_ylabel("처리량 (천 건/초, 파일 읽기 포함)")
    ax[1].set_title("전체 처리 처리량")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "08_main_summary.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_data()
    fig_bloom()
    fig_cms()
    fig_hll()
    fig_reservoir()
    fig_tradeoff()
    fig_main_summary()
    print("figures saved:", sorted(p.name for p in FIG.glob("*.png")))
