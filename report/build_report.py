"""outputs/ 의 실험 결과로 제출용 PDF 보고서를 생성한다.  python report/build_report.py"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
OUT = ROOT / "report"
ASSET = OUT / "assets"

STUDENT = {
    "course": "[과제4] 스트리밍 알고리즘 비교 실험",
    "subtitle": "Bloom Filter · Count-Min Sketch · HyperLogLog · Reservoir Sampling",
    "dept": "컴퓨터공학과",
    "professor": "천세진 교수님",
    "sid": "2243453",
    "name": "우동균",
    "date": "2026/12/01",
    "github": "https://github.com/buildupboy/streaming-algorithms",
}


def J(n):
    return json.load(open(TAB / n))


env, mb, mc, mh, mr = J("env_data.json"), J("main_bloom.json"), J("main_cms.json"), J("main_hll.json"), J("main_reservoir.json")
sb, sc, sh, sr = (pd.read_csv(TAB / f) for f in ["sweep_bloom.csv", "sweep_cms.csv", "sweep_hll.csv", "sweep_reservoir.csv"])
N = env["n_events"]


def kb(x):
    if x < 1024:
        return f"{x:.0f} B"
    return f"{x/1024:.1f} KB" if x < 1024 ** 2 else f"{x/1024**2:.1f} MB"


def pct(x, d=2):
    return f"{x*100:.{d}f}%"


def fig(name, cap, width="100%"):
    return (f'<figure><img src="{(FIG / name).as_uri()}" style="width:{width}">'
            f"<figcaption>{cap}</figcaption></figure>")


def table(rows, header, cls=""):
    h = f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{c}</th>" for c in header) + "</tr></thead><tbody>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return h + "</tbody></table>"


def df_table(df, cls="", bold_min=None):
    rows = df.values.tolist()
    return table(rows, list(df.columns), cls)


# ---------------------------------------------------------------- 파생 수치
tp = lambda t: N / t / 1e3                                     # 천 건/초
algo_only = lambda t, b: max(t - b, 1e-9)

bf_best = sb.loc[sb.groupby("bits_per_elem").fpr.idxmin()]
bf8 = sb[sb.bits_per_elem == 8].set_index("k")
bf10 = sb[sb.bits_per_elem == 10].set_index("k")
slope = np.polyfit(bf_best.bits_per_elem, np.log10(bf_best.fpr), 1)[0]      # log10 FPR per bit
bits_per_decade = -1 / slope

cstd = sc[~sc.conservative]
ccu = sc[sc.conservative]
cpiv = cstd.pivot(index="w", columns="d", values="mae")
cupiv = ccu.pivot(index="w", columns="d", values="mae")
fixed = []
for cells in (8192, 16384, 32768):
    for d in (1, 2, 4, 8):
        w = cells // d
        if w in cpiv.index:
            fixed.append((cells, w, d, cpiv.loc[w, d], cupiv.loc[w, d]))
fixed_df = pd.DataFrame(fixed, columns=["cells", "w", "d", "mae", "mae_cu"])
c2048 = cstd[cstd.w == 2048].set_index("d")

hrms = sh.groupby(["target", "p"]).rel_err.apply(lambda x: np.sqrt(np.mean(x ** 2))).unstack(0)
hraw = sh.groupby(["target", "p"]).rel_err_no_lc.apply(lambda x: np.mean(np.abs(x))).unstack(0)
hlc = sh.groupby(["target", "p"]).rel_err.apply(lambda x: np.mean(np.abs(x))).unstack(0)
rs = sr.groupby(["algo", "k"])[["tvd", "mean_err", "pos_chi2", "per_sec"]].mean()

hll_ratio_struct = mh["mem_exact_peak"] / mh["mem_struct"]
hll_ratio_peak = mh["mem_exact_peak"] / mh["mem_peak"]

# ---------------------------------------------------------------- CSS
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
  @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Noto Sans CJK KR', 'Noto Sans KR', sans-serif; font-size: 10pt; line-height: 1.6; color: #1d2733; }
h1 { font-size: 15pt; color: #12355b; border-bottom: 2px solid #12355b; padding-bottom: 3px; margin: 0 0 8px 0; page-break-after: avoid; }
h2 { font-size: 12pt; color: #12355b; margin: 14px 0 5px 0; page-break-after: avoid; }
h3 { font-size: 10.5pt; color: #2a6f97; margin: 10px 0 4px 0; page-break-after: avoid; }
p { margin: 4px 0 6px 0; text-align: justify; }
.section { page-break-before: always; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 8px 0; font-size: 8.4pt; page-break-inside: avoid; }
th { background: #12355b; color: white; padding: 3px 5px; font-weight: 600; text-align: center; }
td { border-bottom: 1px solid #d8dee6; padding: 2.5px 5px; text-align: center; }
tr:nth-child(even) td { background: #f4f7fa; }
tr.hl td { background: #fff4d6 !important; }
table.left td { text-align: left; }
table.small { font-size: 7.6pt; }
figure { margin: 6px 0 10px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.4pt; color: #5a6878; margin-top: 2px; }
.box { background: #eef4fa; border-left: 4px solid #2a6f97; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.warn { background: #fff7e6; border-left: 4px solid #e0a030; padding: 7px 11px; margin: 8px 0; page-break-inside: avoid; }
.box p, .warn p { margin: 2px 0; }
ul { margin: 3px 0 6px 0; padding-left: 18px; } li { margin: 1px 0; }
@page cover { margin: 20mm 30mm 15mm 30mm; @bottom-center { content: none; } }
.cover { page: cover; position: relative; height: 261mm; font-family: 'Noto Serif CJK KR', serif; color: #000; }
.cover .c-report { position: absolute; top: 20mm; left: 0; right: 0; text-align: center; font-size: 50pt; font-weight: 700; line-height: 1; letter-spacing: 0.22em; padding-left: 0.22em; }
.cover .c-title { position: absolute; top: 44mm; line-height: 1.45; left: 0; right: 0; text-align: center; font-size: 20pt; font-weight: 700; }
.cover .c-emblem { position: absolute; top: 76mm; left: 38mm; width: 74mm; }
.cover .c-info { position: absolute; top: 158mm; right: 0; width: 72mm; border: none; font-size: 15pt; font-weight: 700; margin: 0; }
.cover .c-info td { border: none; background: none !important; padding: 0; height: 11.6mm; }
.cover .c-info td.lab { width: 20mm; text-align: left; }
.cover .c-info td.val { text-align: right; }
.cover .c-info .sp { display: flex; justify-content: space-between; width: 15mm; }
.cover .c-info .sp i { font-style: normal; }
.cover .c-logo { position: absolute; top: 231mm; left: 43mm; width: 64mm; }
.toc { page-break-before: always; font-family: 'Noto Serif CJK KR', serif; }
.toc-title { text-align: center; font-size: 18pt; font-weight: 700; margin: 2mm 0 6mm 0; }
.toc-ch { font-size: 11.5pt; font-weight: 700; margin: 2.6mm 0 0.6mm 0; }
.toc-sec { font-size: 10pt; line-height: 1.5; margin: 0 0 0 7mm; }
.flow { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; margin: 8px 0; font-size: 8.2pt; }
.flow div.n { border: 1.5px solid #2a6f97; border-radius: 5px; padding: 4px 6px; background: #f4f8fb; text-align: center; }
.flow div.a { padding: 0 4px; color: #2a6f97; font-weight: 700; }
code { font-family: 'Noto Sans Mono CJK KR', monospace; font-size: 8.6pt; background: #f0f2f5; padding: 0 3px; }
.two { display: flex; gap: 10px; } .two > div { flex: 1; }
.q { font-weight: 700; color: #12355b; margin-top: 8px; }
""" + """
.ans { background: #fff4d6; border: 2px solid #e0a030; border-radius: 4px; padding: 8px 12px; margin: 8px 0; page-break-inside: avoid; }
.ans .qq { font-weight: 700; color: #8a5a00; font-size: 10.5pt; margin-bottom: 3px; }
.ans p { margin: 3px 0; }
pre { font-family: 'Noto Sans Mono CJK KR', monospace; font-size: 7.8pt; background: #f4f6f8; border: 1px solid #dde3ea;
      padding: 6px 9px; line-height: 1.4; white-space: pre-wrap; page-break-inside: avoid; margin: 5px 0 8px 0; }
.cover .c-sub { position: absolute; top: 66mm; left: 0; right: 0; text-align: center; font-size: 11.5pt; color: #333; }
"""

LABELS = [("학  과", STUDENT["dept"]), ("교수님", STUDENT["professor"]), ("학  번", STUDENT["sid"]),
          ("이  름", STUDENT["name"]), ("제출일", STUDENT["date"])]
info_rows = "".join(
    f'<tr><td class="lab"><span class="sp">{"".join(f"<i>{c}</i>" for c in k.replace(" ", ""))}</span></td>'
    f'<td class="val">{v}</td></tr>' for k, v in LABELS)

H = []
H.append(f"""
<div class="cover">
  <div class="c-report">R E P O R T</div>
  <div class="c-title" style="top:47mm">{STUDENT['course']}</div>
  <div class="c-sub">{STUDENT['subtitle']}</div>
  <img class="c-emblem" src="{(ASSET / 'donga_emblem.jpg').as_uri()}">
  <table class="c-info">{info_rows}</table>
  <img class="c-logo" src="{(ASSET / 'donga_logo.jpg').as_uri()}">
</div>
""")

TOC = [
    ("0. 요약 및 최종 분석 질문 답변", []),
    ("1. 데이터셋 설명", ["1.1 MovieLens 1M 평점 이벤트 스트림", "1.2 스트림 구성과 알고리즘별 질의"]),
    ("2. 선택한 알고리즘 개요", ["2.1 Bloom Filter", "2.2 Count-Min Sketch", "2.3 HyperLogLog", "2.4 Reservoir Sampling"]),
    ("3. 구현 방식", ["3.1 코드 구조와 해시 함수", "3.2 알고리즘별 핵심 로직", "3.3 Ground Truth와 측정 방법", "3.4 정합성 테스트"]),
    ("4. 실험 환경", []),
    ("5. 파라미터 설정", ["5.1 본 실험 파라미터", "5.2 파라미터 비교 실험 범위"]),
    ("6. 정확도 비교 결과", ["6.1 본 실험 정확도 요약", "6.2 Bloom Filter", "6.3 Count-Min Sketch", "6.4 HyperLogLog", "6.5 Reservoir Sampling"]),
    ("7. 메모리 사용량 비교 결과", []),
    ("8. 처리 시간 비교 결과", []),
    ("9. 알고리즘별 장단점 분석", []),
    ("10. 결론 — 최종 분석 질문", ["Q1. 정확도–메모리 trade-off", "Q2. 파라미터 증가 = 성능 향상?", "Q3. 가장 실용적인 알고리즘",
                                   "Q4. 실제 서비스 로그 분석 적용", "한계 및 개선 방향"]),
    ("부록. 재현 방법 및 코드 구조", []),
]
toc_html = "".join(f'<div class="toc-ch">{ch}</div>' + "".join(f'<div class="toc-sec">{x}</div>' for x in secs) for ch, secs in TOC)
H.append(f'<div class="toc"><div class="toc-title">목차</div>{toc_html}</div>')

# ---------------------------------------------------------------- 0. 요약
q1 = (f"메모리를 늘리면 오차는 줄지만 <b>줄어드는 속도가 알고리즘마다 다르다</b>. Bloom Filter는 원소당 비트를 약 {bits_per_decade:.1f}비트 늘릴 때마다 FPR이 1/10로 "
      f"<b>지수적으로</b> 줄고, Count-Min Sketch 오차는 <b>1/w</b>, HyperLogLog와 Reservoir 오차는 <b>1/√메모리</b>로 줄어 정확도를 2배 올리려면 메모리가 4배 든다. "
      f"정확한 계산 대비 메모리는 Bloom {mb['mem_set_peak']/mb['mem_bf_peak']:.0f}배, HLL {hll_ratio_peak:,.0f}배 절약하면서 오차는 1% 수준이었다.")
q2 = (f"<b>아니다.</b> ① Bloom Filter의 해시 개수 k는 최적값 (m/n)ln2를 넘으면 FPR이 오히려 증가한다(m/n=8: k=6 {pct(bf8.loc[6,'fpr'])} → k=12 {pct(bf8.loc[12,'fpr'])}). "
      f"② 같은 메모리에서 CMS depth를 늘리면 width가 줄어 오차가 커진다(8,192칸: d=4 {fixed_df[(fixed_df.cells==8192)&(fixed_df.d==4)].mae.iloc[0]:.0f}건 vs d=8 {fixed_df[(fixed_df.cells==8192)&(fixed_df.d==8)].mae.iloc[0]:.0f}건). "
      f"③ HLL은 p를 키워도 소범위 보정이 없으면 오차가 폭증하고(사용자 수, p=16 raw 오차 {hraw.loc[16,'users']*100:.0f}%), 보정 전환 구간에서는 p를 올렸는데 오차가 커지는 구간도 있었다. "
      f"④ 모든 파라미터 증가는 처리 속도를 떨어뜨렸다.")
q3 = (f"<b>HyperLogLog</b>. 4KB 고정 메모리로 100만 개 고유값을 {pct(abs(mh['acc']['pairs']['rel_err']))} 오차로 세고(정확한 set은 {kb(mh['mem_exact_peak'])}), "
      f"카디널리티가 커져도 메모리가 늘지 않으며, 레지스터별 max로 <b>병합</b>이 되어 분산·시간 구간 집계에 바로 쓸 수 있다. 근소한 차이로 Bloom Filter가 2위.")
q4 = ("단일 알고리즘보다 <b>질문별 조합</b>을 택한다. 일간 순방문자(DAU/UV) 같은 고유 수 지표는 <b>HyperLogLog</b>, 인기 콘텐츠·이상 트래픽(Heavy Hitter) 탐지는 "
      "<b>Count-Min Sketch(Conservative Update)</b>, 중복 이벤트 제거·'이미 본 항목' 필터링은 <b>Bloom Filter</b>, 원본 로그 품질 점검·디버깅용 표본은 <b>Reservoir Sampling</b>. "
      "하나만 고른다면 대시보드의 핵심 지표를 거의 공짜 메모리로 만들어 주는 HyperLogLog를 선택한다.")


def ans(q, a):
    return f'<div class="ans"><div class="qq">{q}</div><p>{a}</p></div>'


H.append(f"""
<div class="section">
<h1>0. 요약 및 최종 분석 질문 답변</h1>
<div class="box">
<p><b>데이터</b> MovieLens 1M 평점 이벤트 {N:,}건을 시간순으로 정렬한 텍스트 로그({env['file_mb']} MB)를 한 줄씩 읽는 스트림으로 처리.</p>
<p><b>구현</b> 과제 요구(2종 이상)보다 많은 <b>4종 전부</b>를 Python으로 직접 구현(해시 함수만 mmh3 사용):
Bloom Filter, Count-Min Sketch(+Conservative Update), HyperLogLog(+Linear Counting 보정), Reservoir Sampling(Algorithm R + 확장 Algorithm L).</p>
<p><b>측정</b> 각 알고리즘을 Ground Truth(set / dict / 전체 저장)와 비교해 정확도·메모리(tracemalloc + 자료구조 크기)·처리 시간을 측정하고,
알고리즘별 핵심 파라미터를 바꾼 <b>파라미터 비교 실험</b>(Bloom 70개, CMS 96개, HLL 260개, Reservoir 80개 설정)을 수행.</p>
</div>
{table([
    ["Bloom Filter", f"m/n={mb['bits_per_elem']:.1f}, k={mb['k']}", f"FPR {pct(mb['fpr'],3)} (이론 {pct(mb['fpr_theory'],3)}), FN 0", f"{kb(mb['mem_bf_peak'])} vs set {kb(mb['mem_set_peak'])}"],
    ["Count-Min Sketch", f"w={mc['std_w']}, d={mc['std_d']}", f"평균 절대오차 {mc['std_mae']:.1f}건 (CU {mc['cu_mae']:.1f}건), 상한 εN 초과 0건", f"{kb(mc['std_mem_peak'])} vs dict {kb(mc['mem_dict_peak'])}"],
    ["HyperLogLog", f"p={mh['p']} (m={mh['m']})", f"상대오차 {pct(mh['acc']['pairs']['rel_err'])} (100만 쌍), 4개 대상 모두 1σ={pct(mh['std_error'])} 이내", f"{kb(mh['mem_peak'])} vs set {kb(mh['mem_exact_peak'])}"],
    ["Reservoir (L)", f"k={mr['k']:,}", f"평점 분포 TVD {pct(mr['L_tvd'])}, 위치 균등성 χ²={mr['L_pos_chi2']:.1f} (&lt;16.9)", f"{kb(mr['L_mem_peak'])} vs 전체 {kb(mr['mem_full_peak'])}"],
], ["알고리즘", "본 실험 파라미터", "정확도", "메모리 (스트리밍 vs 정확)"], "small")}
<h2>최종 분석 질문 답변 (상세 근거는 10장)</h2>
{ans("Q1. 정확도와 메모리 사이에는 어떤 trade-off가 있었는가?", q1)}
{ans("Q2. 파라미터 증가가 항상 성능 향상으로 이어졌는가?", q2)}
{ans("Q3. 어떤 알고리즘이 가장 실용적이라고 판단되는가?", q3)}
{ans("Q4. 실제 서비스 로그 분석에 적용한다면 어떤 알고리즘을 선택할 것인가?", q4)}
</div>
""")

# ---------------------------------------------------------------- 1. 데이터
H.append(f"""
<div class="section">
<h1>1. 데이터셋 설명</h1>
<h2>1.1 MovieLens 1M 평점 이벤트 스트림</h2>
<p>과제 추천 데이터셋인 <b>MovieLens 1M</b>(GroupLens)을 사용했다. 2000~2003년 MovieLens 서비스에서 사용자 6,040명이 영화 3,706편에 남긴
평점 이벤트 1,000,209건으로, 한 건이 <code>UserID::MovieID::Rating::Timestamp</code> 한 줄인 <b>사용자 이벤트 로그</b> 형태라 스트림 처리에 적합하다.
타임스탬프 순으로 정렬해 실제 서비스 로그처럼 시간 순서로 흘러가도록 만들었다(<code>data/prepare_data.py</code>).</p>
{table([
    ["레코드 수", f"{N:,}건 (조건: 100,000건 이상 ✔)"], ["형식 / 크기", f"TXT (:: 구분), {env['file_mb']} MB"],
    ["기간", f"{env['t_min']} ~ {env['t_max']}"], ["고유 사용자", f"{env['n_users']:,}명"], ["고유 영화", f"{env['n_movies']:,}편"],
    ["고유 (사용자, 영화) 쌍", f"{env['n_pairs']:,}개 (중복 없음)"], ["고유 사용자-일(user-day)", f"{env['n_user_days']:,}개"],
    ["영화 빈도 편중", f"최다 {env['movie_max']:,}건 / 중앙값 {env['movie_median']:.0f}건, 상위 10% 영화가 전체의 {pct(env['top10pct_share'],1)}"],
], ["항목", "값"], "left")}
{fig('01_data_overview.png', '그림 1. 데이터 개요 — 영화 빈도의 Zipf형 편중(왼쪽), 평점 분포(가운데), 월별 이벤트 수(오른쪽, 2000년 하반기에 집중)')}
<p>영화 빈도가 소수 인기작에 몰린 <b>긴 꼬리(long-tail) 분포</b>라 Count-Min Sketch의 '인기 항목 vs 드문 항목' 오차 차이를 관찰하기 좋고,
고유값 수가 3,706~1,000,209까지 4단계로 다양해 HyperLogLog를 여러 카디널리티에서 검증할 수 있다.</p>
<p class="small" style="font-size:8.4pt;color:#5a6878">데이터 취득: 실험 환경의 네트워크 정책으로 grouplens 공식 서버 접속이 막혀 GitHub에 공개된 동일 데이터 사본을 사용했다.
레코드 수·고유 사용자/영화 수·평점 분포가 공식 배포본과 완전히 일치함을 확인했다. 준비 스크립트는 공식 배포본을 먼저 시도한다.
MovieLens 이용 약관상 재배포가 제한되어 데이터 파일은 저장소에 포함하지 않았다.</p>

<h2>1.2 스트림 구성과 알고리즘별 질의</h2>
<p>모든 실험은 파일을 <b>한 줄씩 읽는 제너레이터</b>(<code>src/stream.py</code>의 <code>events()</code>)로 처리하며, 전체 데이터를 메모리에 올리지 않는다.
각 알고리즘에는 실제 서비스에서 던질 법한 질문을 하나씩 대응시켰다.</p>
{table([
    ["Bloom Filter", "(사용자, 영화) 쌍", "“이 사용자가 이 영화를 이미 평가했는가?” — 추천 목록에서 이미 본 영화 제외"],
    ["Count-Min Sketch", "영화 ID", "“영화별 평점 이벤트 수는?” — 인기 영화 집계, Top-10"],
    ["HyperLogLog", "사용자 / 영화 / 사용자-일 / 쌍", "“고유 사용자·영화·일간 활성 세션·평가 쌍은 몇 개인가?”"],
    ["Reservoir Sampling", "이벤트 (위치, 평점)", "“전체 로그를 대표하는 표본 k건” — 평점 분포 추정"],
], ["알고리즘", "스트림 키", "답하려는 질문"], "left small")}
</div>
""")

# ---------------------------------------------------------------- 2. 알고리즘 개요
H.append(f"""
<div class="section">
<h1>2. 선택한 알고리즘 개요</h1>
<p>과제의 4개 알고리즘을 모두 구현했다. 네 알고리즘 모두 <b>입력 크기와 무관하거나(고정) 매우 작은 메모리</b>로 근사 답을 내며, 오차를 수식으로 보장한다.</p>
{table([
    ["Bloom Filter", "원소 포함 여부", "m비트 배열 + k개 해시", "FN 없음, FPR ≈ (1−e<sup>−kn/m</sup>)<sup>k</sup>", "O(m), m ≈ 9.6n비트(1%)"],
    ["Count-Min Sketch", "항목별 빈도", "d×w 카운터 표, 행별 해시 1개, 최솟값", "추정 ≥ 실제, 오차 ≤ εN (확률 ≥ 1−δ), ε=e/w, δ=e<sup>−d</sup>", "O(w·d), N과 무관"],
    ["HyperLogLog", "고유 원소 수", "m=2<sup>p</sup> 레지스터에 선행 0 개수 최댓값", "표준오차 ≈ 1.04/√m", "O(m) 바이트, 카디널리티와 무관"],
    ["Reservoir Sampling", "균등 무작위 표본", "i번째 원소를 확률 k/i로 교체", "모든 원소의 표본 포함 확률 = k/N", "O(k)"],
], ["알고리즘", "목적", "자료구조 / 원리", "정확도 보장", "메모리"], "left small")}

<h2>2.1 Bloom Filter</h2>
<p>m비트 배열과 k개의 해시 함수를 쓴다. 삽입 시 k개 위치의 비트를 1로 만들고, 질의 시 k개 비트가 <b>모두 1이면 “있을 수 있음”, 하나라도 0이면 “확실히 없음”</b>이라 답한다.
없는 원소의 k개 비트가 우연히 모두 1이면 오탐(False Positive)이 생기지만, 있는 원소를 없다고 하는 경우(False Negative)는 원리상 없다.
원소 n개를 넣은 뒤 오탐률은 (1−e<sup>−kn/m</sup>)<sup>k</sup>이고, 이를 최소화하는 k = (m/n)ln2일 때 FPR ≈ 0.6185<sup>m/n</sup>이다.
목표 FPR p가 주어지면 m = −n ln p/(ln2)², k = (m/n)ln2로 정한다.</p>

<h2>2.2 Count-Min Sketch</h2>
<p>d행 × w열의 카운터 표를 두고, 행마다 다른 해시로 열을 골라 해당 칸을 +1 한다. 빈도 질의는 d개 칸의 <b>최솟값</b>을 반환한다.
다른 항목과 같은 칸을 공유(충돌)하면 값이 커지기만 하므로 <b>추정치는 항상 실제 이상(과대추정)</b>이고,
ε=e/w, δ=e<sup>−d</sup>에 대해 확률 1−δ 이상으로 오차 ≤ εN(N=전체 이벤트 수)이 보장된다.
확장 기법으로 <b>Conservative Update(CU)</b>도 구현했다. CU는 갱신할 때 d개 칸 중 현재 최솟값+1보다 작은 칸만 올려 불필요한 과대추정을 줄인다.</p>

<h2>2.3 HyperLogLog</h2>
<p>해시값의 2진 표현에서 ‘선행 0이 r개 연속’될 확률은 2<sup>−(r+1)</sup>이므로, 관측된 최대 선행 0 개수로 고유 원소 수의 로그를 추정할 수 있다.
분산을 줄이려고 해시 상위 p비트로 m=2<sup>p</sup>개 버킷 중 하나를 고르고, 버킷별 최댓값의 <b>조화평균</b>으로 추정한다: E = α<sub>m</sub>m²/Σ2<sup>−M[j]</sup>.
추정이 2.5m 이하로 작을 때는 비어 있는 버킷 수 V로 <b>Linear Counting</b>(m·ln(m/V))을 쓰는 소범위 보정이 필요하다.
64비트 해시를 써서 대범위 보정은 필요 없다. 같은 해시를 쓰는 두 HLL은 레지스터별 max로 합칠 수 있다(병합 가능).</p>

<h2>2.4 Reservoir Sampling</h2>
<p>전체 길이를 모르는 스트림에서 k개를 균등하게 뽑는다. <b>Algorithm R</b>(Vitter)은 처음 k개를 채운 뒤 i번째 원소를 확률 k/i로 표본의 임의 위치와 바꾼다.
귀납적으로 모든 원소가 최종 표본에 들어갈 확률이 정확히 k/N이 된다. 다만 모든 원소마다 난수를 하나씩 만든다.
확장 기법 <b>Algorithm L</b>(Li, 1994)은 다음 교체 위치까지 <b>건너뛸 개수를 기하분포로 한 번에 뽑아</b>, 기대 난수 호출 수를 O(k(1+log(N/k)))로 줄인다.</p>
</div>
""")

# ---------------------------------------------------------------- 3. 구현
H.append(f"""
<div class="section">
<h1>3. 구현 방식</h1>
<h2>3.1 코드 구조와 해시 함수</h2>
{table([
    ["src/stream.py", "파일을 한 줄씩 읽는 제너레이터 events(), 알고리즘별 키 생성"],
    ["src/algorithms.py", "BloomFilter, CountMinSketch, HyperLogLog, ReservoirR, ReservoirL — 4종 직접 구현 (약 230줄)"],
    ["src/experiments.py", "Ground Truth 계산, 본 실험(정확도·메모리·시간), 파라미터 비교 실험 → outputs/tables"],
    ["src/figures.py, report/build_report.py", "그림 8종, 본 보고서 PDF 생성"],
    ["tests/test_algorithms.py", "정합성 테스트 5종"],
], ["파일", "역할"], "left small")}
<p>외부 라이브러리는 해시 함수 <b>MurmurHash3(mmh3)</b>만 쓰고, 자료구조와 갱신·질의 로직은 모두 직접 작성했다. mmh3는 빠르고 분포가 고른 비암호학적 해시다.
<code>mmh3.hash64(key, seed)</code>는 128비트 해시를 64비트 정수 두 개(h1, h2)로 돌려준다. Bloom Filter와 CMS처럼 해시가 여러 개 필요한 곳에서는
<b>Kirsch–Mitzenmacher 기법</b> g<sub>i</sub>(x) = h1 + i·h2 (mod m)으로 해시 2개에서 k개를 만들었다. 해시를 k번 계산하지 않아도 오탐률이 점근적으로 같다는 것이 증명된 방법이다.</p>

<h2>3.2 알고리즘별 핵심 로직</h2>
<div class="two"><div>
<pre># Bloom Filter — 삽입/질의
h1, h2 = mmh3.hash64(key, seed)
for i in range(k):
    idx = (h1 + i*h2) % m
    bits[idx &gt;&gt; 3] |= 1 &lt;&lt; (idx &amp; 7)      # 삽입
#   if not bits[idx&gt;&gt;3] &amp; (1&lt;&lt;(idx&amp;7)):
#       return False                       # 질의: 하나라도 0 → 없음
# return True                              # 모두 1 → 아마 있음</pre>
<pre># Count-Min Sketch — 갱신/추정 (+Conservative)
cols = [(h1 + i*h2) % w for i in range(d)]
if conservative:
    new = min(T[i][c] for i,c in enumerate(cols)) + 1
    for i,c in enumerate(cols): T[i][c] = max(T[i][c], new)
else:
    for i,c in enumerate(cols): T[i][c] += 1
estimate = min(T[i][c] for i,c in enumerate(cols))</pre>
</div><div>
<pre># HyperLogLog — 갱신/추정
x   = mmh3.hash64(key, seed)[0]           # 64-bit
j   = x &gt;&gt; (64 - p)                       # 상위 p비트 = 버킷
w   = x &amp; ((1 &lt;&lt; (64-p)) - 1)
rho = (64 - p) - w.bit_length() + 1       # 선행 0 + 1
M[j] = max(M[j], rho)
E = alpha * m*m / sum(2**-r for r in M)
if E &lt;= 2.5*m and M.count(0) &gt; 0:
    E = m * log(m / M.count(0))           # Linear Counting</pre>
<pre># Reservoir — Algorithm R / L
n += 1                                    # R
if n &lt;= k: S.append(x)
elif (j := randrange(n)) &lt; k: S[j] = x
# L: 표본이 찬 뒤 W = exp(log(U)/k),
#    next += floor(log(U)/log(1-W)) + 1   # 건너뛰기
#    n == next 일 때만 S[randrange(k)] = x,
#    W *= exp(log(U)/k)</pre>
</div></div>
<p>메모리 표현: Bloom은 <code>bytearray</code>(비트 단위 패킹), CMS는 <code>array('I')</code>(32비트 부호 없는 정수) d개,
HLL은 <code>bytearray</code>(레지스터당 1바이트, 이론상 6비트면 충분), Reservoir는 크기 k의 리스트다.</p>

<h2>3.3 Ground Truth와 측정 방법</h2>
{table([
    ["Bloom Filter", "Python set — 실제 포함 여부", "실제로 없는 쌍 200,000개(무작위 생성 후 set으로 검증) 질의 → FPR, 있는 쌍 1,000,209개 전부 질의 → FN"],
    ["Count-Min Sketch", "dict — 정확한 영화별 빈도", "3,706편 전체의 절대오차·상대오차, 상위 100편 / 하위 50% 상대오차, εN 상한 만족 비율, Top-10 일치"],
    ["HyperLogLog", "set — 실제 고유 개수", "상대오차 (추정−실제)/실제, 해시 seed 5개의 RMS 오차"],
    ["Reservoir", "전체 데이터의 평점 분포", "표본 평점 분포와의 TVD = ½Σ|p̂−p|, 평균 평점 오차, 10개 시간 구간 χ² 균등성 검정"],
], ["알고리즘", "Ground Truth", "정확도 지표"], "left small")}
<ul>
<li><b>메모리</b>: 두 가지로 쟀다. ① <b>자료구조 크기</b>: 비트/카운터/레지스터 배열의 실제 바이트 수. ② <b>tracemalloc 최대치</b>: 처리 중 Python 힙 사용량의 최대값으로, 객체 오버헤드까지 포함한다. Ground Truth(set·dict·전체 리스트)도 같은 방법으로 쟀다.</li>
<li><b>시간</b>: <code>time.perf_counter()</code>로 파일 읽기부터 끝까지 전체 처리 시간을 재고, 처리량(건/초) = N/시간으로 계산했다.
파일 읽기·파싱·키 생성만 하는 <b>기준선</b> 시간을 따로 재서 ‘알고리즘만의 시간 = 전체 − 기준선’도 보고했다.
tracemalloc은 실행을 느리게 하므로 시간 측정 실행과 메모리 측정 실행을 분리했다.</li>
<li><b>파라미터 비교 실험</b>은 수백 개 설정을 반복하므로 키 시퀀스를 한 번 만들어 재사용했다. 알고리즘 클래스는 본 실험과 같은 것을 썼다.</li>
</ul>

<h2>3.4 정합성 테스트</h2>
<p><code>tests/test_algorithms.py</code>의 5개 테스트를 모두 통과했다.
① Bloom: False Negative 0, FPR이 목표 1% 근처(0.5~2%).
② CMS: 모든 항목에서 추정 ≥ 실제, CU 추정 ≤ 표준 추정.
③ HLL: n=200,000에서 오차가 3σ 이내.
④ HLL 소범위: n=100에서 오차 5 미만.
⑤ Reservoir R/L: 60개 스트림에서 k=6을 30,000번 뽑았을 때 원소별 포함 횟수가 균등(χ² &lt; 99.6, 자유도 59, 유의수준 0.001).</p>
</div>
""")

# ---------------------------------------------------------------- 4~5. 환경, 파라미터
H.append(f"""
<div class="section">
<h1>4. 실험 환경</h1>
{table([
    ["CPU", f"{env['cpu']} × {env['cpu_count']}코어 (클라우드 Linux VM)"], ["메모리", f"{env['ram_gb']} GB"],
    ["OS", env["platform"]], ["언어", f"Python {env['python']} (CPython, 단일 스레드)"],
    ["라이브러리", f"mmh3 5.x (해시), numpy {env['numpy']}, pandas {env['pandas']} (결과 집계·그림 전용)"],
    ["측정 도구", "time.perf_counter (시간), tracemalloc (Python 힙 최대 사용량)"],
    ["난수 시드", "42 (본 실험), 해시 seed 0~4 (HLL 반복), 난수 seed 0~9 (Reservoir 반복)"],
    ["파일 읽기·파싱 속도", f"{env['parse_throughput']/1e6:.2f}백만 줄/초 (알고리즘 없이 읽기만)"],
], ["항목", "값"], "left")}

<h1 style="margin-top:14px">5. 파라미터 설정</h1>
<h2>5.1 본 실험 파라미터</h2>
<p>본 실험은 ‘실무에서 흔히 쓰는 목표 정확도’로 파라미터를 정했다.</p>
{table([
    ["Bloom Filter", "목표 FPR p = 1%, n = 1,000,209", f"m = {mb['m_bits']:,}비트 ({kb(mb['mem_bf_struct'])}, {mb['bits_per_elem']:.2f}비트/원소), k = {mb['k']}"],
    ["Count-Min Sketch", "ε = 0.001, δ = 0.01", f"w = ⌈e/ε⌉ = {mc['std_w']:,}, d = ⌈ln(1/δ)⌉ = {mc['std_d']} → {kb(mc['std_mem_struct'])}, 오차 상한 εN = {mc['std_bound']:.0f}건"],
    ["HyperLogLog", "p = 12", f"m = 4,096 레지스터 = 4 KB, 이론 표준오차 {pct(mh['std_error'])}"],
    ["Reservoir Sampling", "k = 10,000 (전체의 1%)", "Algorithm R, Algorithm L 모두"],
], ["알고리즘", "설정 기준", "결정된 파라미터"], "left small")}
<h2>5.2 파라미터 비교 실험 범위 (선택사항 +3점)</h2>
{table([
    ["Bloom Filter", "비트/원소 m/n ∈ {2, 4, 6, 8, 10, 12, 16} × 해시 개수 k ∈ {1, 2, 3, 4, 5, 6, 7, 8, 10, 12}", "70"],
    ["Count-Min Sketch", "width w ∈ {64, …, 8192} (8단계) × depth d ∈ {1, 2, 3, 4, 6, 8} × {Standard, Conservative}", "96"],
    ["HyperLogLog", "p ∈ {4, …, 16} (m = 16 ~ 65,536) × 대상 4종 × 해시 seed 5개, 보정 유무 동시 기록", "260"],
    ["Reservoir Sampling", "k ∈ {100, 1,000, 10,000, 100,000} × {R, L} × 난수 seed 10개", "80"],
], ["알고리즘", "비교 파라미터", "설정 수"], "left small")}
</div>
""")

# ---------------------------------------------------------------- 6. 정확도
acc = mh["acc"]
hll_rows = [[{"users": "고유 사용자", "movies": "고유 영화", "user_days": "고유 사용자-일", "pairs": "고유 평가 쌍"}[k],
             f"{v['true']:,}", f"{v['est']:,.0f}", f"{v['rel_err']*100:+.2f}%", f"{v['raw']:,.0f}"] for k, v in acc.items()]
bf_tab = [[int(r.bits_per_elem), kb(r.mem_bytes), int(r.k), f"{r.k_opt:.1f}", pct(r.fpr, 3), pct(r.fpr_theory, 3)]
          for r in bf_best.assign(k_opt=bf_best.bits_per_elem * math.log(2)).itertuples()]
cms_w = cstd[cstd.d == 4].set_index("w")
ccu4 = ccu[ccu.d == 4].set_index("w")
cms_rows = [[w, kb(cms_w.loc[w, 'mem_bytes']), f"{cms_w.loc[w,'mae']:.1f}", f"{ccu4.loc[w,'mae']:.1f}",
             pct(cms_w.loc[w, 'mre_top100']), pct(ccu4.loc[w, 'mre_top100']), f"{cms_w.loc[w,'top10_overlap']}/10",
             f"{ccu4.loc[w,'top10_overlap']}/10", pct(cms_w.loc[w, 'exact_ratio'], 1)] for w in [256, 512, 1024, 2048, 4096, 8192]]
hll_p_rows = [[p, 1 << p, pct(1.04 / math.sqrt(1 << p)), *[pct(hrms.loc[p, t]) for t in ["movies", "users", "user_days", "pairs"]]] for p in range(4, 17, 2)]
rs_rows = [[k, *[pct(rs.loc[(a, k), "tvd"]) for a in "RL"], *[f"{rs.loc[(a, k), 'mean_err']:.4f}" for a in "RL"],
            *[f"{rs.loc[(a, k), 'pos_chi2']:.1f}" for a in "RL"]] for k in [100, 1000, 10000, 100000]]

H.append(f"""
<div class="section">
<h1>6. 정확도 비교 결과</h1>
<h2>6.1 본 실험 정확도 요약</h2>
{table([
    ["Bloom Filter", "False Positive Rate", f"<b>{pct(mb['fpr'],3)}</b> ({mb['fp']:,}/{mb['n_neg']:,})", f"이론 {pct(mb['fpr_theory'],3)}, 목표 1%", f"FN {mb['fn']}건 / 1,000,209"],
    ["Count-Min Sketch", "평균 절대오차 (3,706편)", f"<b>{mc['std_mae']:.1f}건</b> (CU {mc['cu_mae']:.1f}건)", f"보장 상한 εN = {mc['std_bound']:.0f}건", f"최대오차 {mc['std_max_err']}건 (CU {mc['cu_max_err']}건), 상한 내 {pct(mc['std_within_bound'],0)}"],
    ["", "상위 100편 평균 상대오차", f"<b>{pct(mc['std_mre_top100'])}</b> (CU {pct(mc['cu_mre_top100'],3)})", "", f"Top-10 일치 {mc['std_top10_overlap']}/10 (CU {mc['cu_top10_overlap']}/10)"],
    ["", "정확히 일치한 영화 비율", f"{pct(mc['std_exact_ratio'],1)} (CU {pct(mc['cu_exact_ratio'],1)})", "", f"하위 50% 상대오차 {pct(mc['std_mre_tail50'],0)}"],
    ["HyperLogLog", "상대오차 (평가 쌍 100만)", f"<b>{mh['acc']['pairs']['rel_err']*100:+.2f}%</b>", f"이론 표준오차 ±{pct(mh['std_error'])}", "4개 대상 모두 ±1σ 이내"],
    ["Reservoir R", "평점 분포 TVD / 평균 평점", f"<b>{pct(mr['R_tvd'])}</b> / {mr['R_mean']:.3f}", f"실제 평균 {mr['true_mean']:.3f}", f"위치 균등성 χ² = {mr['R_pos_chi2']:.1f}"],
    ["Reservoir L", "평점 분포 TVD / 평균 평점", f"<b>{pct(mr['L_tvd'])}</b> / {mr['L_mean']:.3f}", f"실제 평균 {mr['true_mean']:.3f}", f"위치 균등성 χ² = {mr['L_pos_chi2']:.1f}"],
], ["알고리즘", "지표", "결과", "기준 / 이론", "비고"], "small")}
<p>네 알고리즘 모두 <b>이론이 예측한 범위의 정확도</b>를 냈다. Bloom Filter의 실측 FPR({pct(mb['fpr'],3)})은 이론값({pct(mb['fpr_theory'],3)})과 0.003%p 차이이고,
False Negative는 100만 건 중 0건이었다. CMS는 최대오차 {mc['std_max_err']}건이 상한 εN({mc['std_bound']:.0f}건) 안에 들어 오차 보장이 실제로 지켜졌다.
χ² 검정 임계값(자유도 9, 유의수준 0.05)은 16.9로, Reservoir의 두 χ² 값 모두 이보다 작아 표본이 시간 구간별로 고르게 뽑혔다.</p>

<h2>6.2 Bloom Filter — FPR</h2>
{fig('02_bloom_sweep.png', '그림 2. Bloom Filter 파라미터 비교 — ① m/n별 FPR(k별 곡선) ② k에 따른 U자형 FPR(점선=이론) ③ k에 따른 처리량')}
{table(bf_tab, ["비트/원소 m/n", "메모리", "최적 k (실측)", "이론 최적 k=(m/n)ln2", "실측 FPR", "이론 FPR"], "small")}
<ul>
<li><b>메모리–정확도</b>: 비트/원소를 2 늘릴 때마다 FPR이 약 1/{10**(-slope*2):.1f}로 줄었다. 즉 원소당 약 <b>{bits_per_decade:.1f}비트마다 FPR 1/10</b>로, 지수적 감소다.
16비트/원소(2 MB)에서 FPR {pct(bf_best.fpr.min(),3)}까지 내려갔다.</li>
<li><b>k의 U자형</b>: k가 너무 작으면 비트 하나만 확인해 걸러내는 힘이 약하고, 너무 크면 배열이 1로 빨리 차서(포화) 오탐이 는다. 실측 최적 k가 이론 (m/n)ln2와 거의 같았다.</li>
<li>모든 설정에서 실측 FPR이 이론 곡선(점선)과 겹쳐, 직접 구현한 해시·비트 연산이 이론 가정(균등 해시)을 만족함을 확인했다.</li>
</ul>
</div>
""")

H.append(f"""
<div class="section">
<h2>6.3 Count-Min Sketch — 빈도 추정 오차</h2>
{fig('03_cms_sweep.png', '그림 3. CMS 파라미터 비교 — ① w·d별 평균 절대오차와 보장 상한 εN ② 인기/비인기 영화의 상대오차, Standard vs Conservative ③ d에 따른 처리량')}
{table(cms_rows, ["w (d=4)", "메모리", "MAE Std", "MAE CU", "상위100 상대오차 Std", "상위100 CU", "Top-10 Std", "Top-10 CU", "정확 일치(Std)"], "small")}
{fig('04_cms_scatter.png', '그림 4. 본 실험(w=2719, d=5) 영화별 실제 vs 추정 빈도 — 점선 위로만 벗어남(항상 과대추정), CU가 대각선에 더 붙음', '88%')}
<ul>
<li><b>오차 ∝ 1/w</b>: w를 2배로 하면 평균 절대오차가 대략 절반 이하로 줄었다. 이론 상한 εN(그림 3① 점선)은 실제 오차보다 훨씬 느슨한 최악의 경우 보장이다.</li>
<li><b>인기 vs 비인기 항목</b>: 충돌로 더해지는 오차는 항목 빈도와 상관없이 비슷한 크기라서, 3,000건짜리 인기 영화에는 1%지만 몇 건짜리 영화에는 수백 %가 된다.
CMS는 <b>Heavy Hitter(인기 항목) 탐지에 강하고 꼬리(long-tail) 항목에는 약하다</b>.</li>
<li><b>Conservative Update</b>는 같은 메모리에서 MAE를 크게 줄였다(w=2048, d=4: {cms_w.loc[2048,'mae']:.1f} → {ccu4.loc[2048,'mae']:.1f}건). 특히 w=256처럼 작은 표에서도 Top-10을 10/10 맞혔다. 대가는 갱신 속도 저하다.</li>
<li><b>δ 보장 확인</b>: d=1(δ=0.37)에서도 상한 εN을 넘은 영화가 최대 12.5%로, 보장(≥63%)보다 훨씬 좋았다. d≥4에서는 거의 100%가 상한 안에 있었다.</li>
</ul>

<h3>같은 메모리에서 w와 d의 배분 (Standard 평균 절대오차)</h3>
{table([[int(r.cells), f"{kb(r.cells*4)}", int(r.w), int(r.d), f"{r.mae:.1f}", f"{r.mae_cu:.1f}"] for r in fixed_df.itertuples()],
       ["총 칸 수 w×d", "메모리", "w", "d", "MAE Standard", "MAE CU"], "small")}
<p>메모리(칸 수)를 고정하면 <b>d를 늘릴수록 좋아지지 않는다</b>. d가 커지면 w가 줄어 행마다 충돌이 늘기 때문이다.
8,192칸에서는 d=2~4가 가장 좋고 d=8은 d=1과 비슷하게 나빠졌다. 이론적으로도 같은 메모리에서는 w를 충분히 크게 두고 d는 3~5 정도가 효율적이다.</p>
</div>
""")

H.append(f"""
<div class="section">
<h2>6.4 HyperLogLog — 고유 개수 추정 오차</h2>
{table(hll_rows, ["대상", "실제 고유 수", "HLL 추정 (p=12)", "상대오차", "raw 추정(보정 전)"], "small")}
{fig('05_hll_sweep.png', '그림 5. HLL 파라미터 비교 — ① m에 따른 RMS 오차와 이론 1.04/√m ② 소범위 보정(Linear Counting) 유무 ③ 스트림 진행 중 오차 추이')}
{table(hll_p_rows, ["p", "m (bytes)", "이론 1.04/√m", "영화 3,706", "사용자 6,040", "사용자-일 22,814", "쌍 1,000,209"], "small")}
<ul>
<li><b>√m 법칙 확인</b>: 레지스터를 4배로 늘리면 오차가 약 절반이 되어 실측 RMS 오차가 이론선 1.04/√m을 따라갔다. 단 해시 seed가 5개뿐이라 개별 점은 들쭉날쭉하다.</li>
<li><b>카디널리티와 무관한 메모리</b>: 고유 수가 3,706이든 1,000,209든 같은 4 KB로 비슷한 상대오차(≈1%)를 냈다.</li>
<li><b>소범위 보정이 필수</b>: m이 실제 고유 수보다 크면 버킷 대부분이 비어 raw 조화평균 추정이 크게 부풀려진다.
사용자 6,040명을 p=16(m=65,536)으로 세면 raw 오차가 {hraw.loc[16,'users']*100:.0f}%였지만, Linear Counting으로 보정하면 {pct(hlc.loc[16,'users'])}로 정확해졌다(그림 5②).</li>
<li><b>보정 전환 구간의 편향</b>: 추정치가 2.5m 근처라 보정 여부가 바뀌는 구간에서 raw 추정의 편향이 드러난다.
예를 들어 사용자-일 22,814개를 p=13(2.5m=20,480)으로 세면 오차 {pct(hrms.loc[13,'user_days'])}로 p=12({pct(hrms.loc[12,'user_days'])})보다 오히려 컸다.
실무용 HyperLogLog++는 이 구간에 경험적 편향 보정 표를 쓴다.</li>
<li>스트림 진행 중(그림 5③)에도 추정 오차가 대부분 ±2σ(±3.3%) 안에 머물렀다. 언제 질의해도 그 시점까지의 고유 수를 바로 얻을 수 있다.</li>
</ul>

<h2>6.5 Reservoir Sampling — 표본 대표성</h2>
{fig('06_reservoir_sweep.png', '그림 6. Reservoir 비교 — ① k에 따른 평점 분포 TVD(seed 10개 평균±표준편차) ② R vs L 처리량 ③ 본 실험 표본의 시간 구간별 분포')}
{table(rs_rows, ["k", "TVD (R)", "TVD (L)", "평균 평점 오차 (R)", "평균 평점 오차 (L)", "χ² (R)", "χ² (L)"], "small")}
<ul>
<li>표본 크기 k가 100배 커지면 평점 분포 오차(TVD)가 약 1/10로 줄어 <b>1/√k 법칙</b>을 따랐다. k=10,000(1%)이면 평균 평점 오차가 0.01점 미만이다.</li>
<li>R과 L은 같은 분포에서 표본을 뽑으므로 정확도 차이는 무작위 변동 수준이다. 모든 k에서 평균 χ²가 자유도 9의 기대값(9) 근처라 시간적 편향이 없었다.</li>
<li>2000년 하반기에 이벤트가 몰린 데이터(그림 1)여서 ‘최근 N건’이나 ‘하루 1건’ 같은 단순 표본은 편향되지만, Reservoir 표본은 스트림 전 구간을 고르게 대표했다.</li>
</ul>
</div>
""")

# ---------------------------------------------------------------- 7. 메모리
mem_rows = [
    ["Bloom Filter", kb(mb["mem_bf_struct"]), kb(mb["mem_bf_peak"]), "set (100만 쌍)", kb(mb["mem_set_peak"]), f"{mb['mem_set_peak']/mb['mem_bf_peak']:.0f}배"],
    ["Count-Min Sketch", kb(mc["std_mem_struct"]), kb(mc["std_mem_peak"]), "dict (3,706편)", kb(mc["mem_dict_peak"]), f"{mc['mem_dict_peak']/mc['std_mem_peak']:.1f}배"],
    ["HyperLogLog", kb(mh["mem_struct"]), kb(mh["mem_peak"]), "set (100만 쌍)", kb(mh["mem_exact_peak"]), f"{hll_ratio_peak:,.0f}배"],
    ["Reservoir (L)", "k=10,000건", kb(mr["L_mem_peak"]), "전체 이벤트 리스트", kb(mr["mem_full_peak"]), f"{mr['mem_full_peak']/mr['L_mem_peak']:.0f}배"],
]
H.append(f"""
<div class="section">
<h1>7. 메모리 사용량 비교 결과</h1>
{table(mem_rows, ["알고리즘", "자료구조 크기", "tracemalloc 최대", "Ground Truth", "GT 최대", "절감 배율"], "small")}
{fig('08_main_summary.png', '그림 7. 본 실험 메모리(왼쪽, log 축)와 전체 처리량(오른쪽) — 파랑: 스트리밍 알고리즘, 빨강: 정확한 계산')}
{fig('07_tradeoff.png', '그림 8. 알고리즘별 메모리–정확도 곡선 (빨간 점선 = 정확한 계산에 필요한 메모리)')}
<ul>
<li><b>Bloom Filter</b>: 100만 개 문자열 키를 set에 담으면 키 객체와 해시 테이블 오버헤드로 {kb(mb['mem_set_peak'])}가 들지만, Bloom은 원소당 9.6비트인 {kb(mb['mem_bf_struct'])}로 FPR 1%를 냈다. 키 길이와 무관하게 원소당 비트 수만으로 크기가 정해진다.</li>
<li><b>HyperLogLog</b>: 가장 극적이다. 자료구조 4 KB로 {kb(mh['mem_exact_peak'])} set을 대체했다(자료구조 기준 {hll_ratio_struct:,.0f}배, 힙 최대치 기준 {hll_ratio_peak:,.0f}배 절감). 고유 수가 늘어도 메모리는 그대로다.</li>
<li><b>Count-Min Sketch</b>: 이 데이터의 키 공간이 3,706편으로 작아 정확한 dict도 {kb(mc['mem_dict_peak'])}에 불과해 절감 폭이 작았다.
CMS의 진가는 키가 수천만 개(URL, IP, 검색어)라 dict가 메모리에 안 들어갈 때 드러난다. CMS 크기는 w·d로 고정되고 키 수와 무관하기 때문이다.</li>
<li><b>Reservoir</b>: 메모리가 표본 크기 k에 정비례한다(그림 8 오른쪽 기울기 일정). 전체 1%만 저장해도 분포 오차 1% 미만이다.</li>
<li>tracemalloc 최대치가 자료구조 크기보다 조금 큰 것은 Python 객체 헤더, 처리 중 임시 객체(키 문자열·해시 튜플) 때문이다.</li>
</ul>
</div>
""")

# ---------------------------------------------------------------- 8. 시간
time_rows = [
    ["Bloom Filter (삽입)", f"{mb['t_bf_total']:.2f}s", f"{tp(mb['t_bf_total']):,.0f}", f"{algo_only(mb['t_bf_total'], mb['t_base']):.2f}s", f"{mb['t_set_total']:.2f}s", f"{algo_only(mb['t_set_total'], mb['t_base']):.2f}s"],
    ["Count-Min Sketch (Std)", f"{mc['std_t_total']:.2f}s", f"{tp(mc['std_t_total']):,.0f}", f"{algo_only(mc['std_t_total'], mc['t_base']):.2f}s", f"{mc['t_dict_total']:.2f}s", f"{algo_only(mc['t_dict_total'], mc['t_base']):.2f}s"],
    ["Count-Min Sketch (CU)", f"{mc['cu_t_total']:.2f}s", f"{tp(mc['cu_t_total']):,.0f}", f"{algo_only(mc['cu_t_total'], mc['t_base']):.2f}s", "", ""],
    ["HyperLogLog", f"{mh['t_total']:.2f}s", f"{tp(mh['t_total']):,.0f}", f"{algo_only(mh['t_total'], mh['t_base']):.2f}s", f"{mh['t_exact_total']:.2f}s", f"{algo_only(mh['t_exact_total'], mh['t_base']):.2f}s"],
    ["Reservoir R", f"{mr['R_t_total']:.2f}s", f"{tp(mr['R_t_total']):,.0f}", f"{algo_only(mr['R_t_total'], mr['t_base']):.2f}s", f"{mr['t_full_total']:.2f}s", f"{algo_only(mr['t_full_total'], mr['t_base']):.2f}s"],
    ["Reservoir L", f"{mr['L_t_total']:.2f}s", f"{tp(mr['L_t_total']):,.0f}", f"{algo_only(mr['L_t_total'], mr['t_base']):.2f}s", "", ""],
]
H.append(f"""
<div class="section">
<h1>8. 처리 시간 비교 결과</h1>
{table(time_rows, ["알고리즘", "전체 시간", "처리량 (천 건/초)", "알고리즘만", "Ground Truth 전체", "GT 알고리즘만"], "small")}
<p style="font-size:8.4pt;color:#5a6878">전체 시간 = 1,000,209줄 파일 읽기·파싱·키 생성 + 알고리즘 갱신. ‘알고리즘만’ = 전체 − 기준선(읽기·파싱·키 생성만 한 시간, {mb['t_base']:.2f}~{mh['t_base']:.2f}s).
Bloom 질의 처리량: 음성 질의 200,000건에 {mb['t_query_bf']:.3f}s ({200000/mb['t_query_bf']/1e6:.1f}백만 건/초), set은 {mb['t_query_set']:.3f}s.</p>
<ul>
<li>모든 알고리즘이 <b>초당 약 47만~196만 건</b>을 처리해 100만 건 스트림을 0.5~2.1초에 끝냈다. 순서는 Reservoir L &gt; Reservoir R &gt; HLL &gt; CMS &gt; Bloom이다.
<b>해시 계산 횟수와 갱신하는 칸 수</b>(Bloom k=7, CMS d=5, HLL 1, Reservoir 0~1)가 그대로 속도 차이가 됐다.</li>
<li><b>정직한 관찰 — Python에서는 정확한 계산이 더 빨랐다.</b> CPython의 set/dict는 C로 구현된 해시 테이블이라 원소 하나에 C 함수 한 번이면 되지만,
직접 구현한 스케치는 원소마다 인터프리터에서 k·d번 반복문을 돈다. C/C++/Java 구현(Redis HyperLogLog, Guava BloomFilter 등)에서는
스케치가 작은 고정 배열이라 CPU 캐시에 들어가 오히려 빠르다. 이 실험에서 스트리밍 알고리즘의 결정적 이점은 <b>속도가 아니라 메모리</b>다.</li>
<li><b>파라미터와 시간</b>: Bloom은 k=1→12에서 삽입 처리량이 {sb[(sb.bits_per_elem==10)&(sb.k==1)].add_per_sec.iloc[0]/1e6:.1f}→{sb[(sb.bits_per_elem==10)&(sb.k==12)].add_per_sec.iloc[0]/1e6:.2f}백만 건/초,
CMS는 d=1→8에서 {c2048.loc[1,'add_per_sec']/1e6:.1f}→{c2048.loc[8,'add_per_sec']/1e6:.2f}백만 건/초로 떨어졌다(그림 2③, 3③). CU는 최솟값 계산 때문에 Standard보다 30~50% 느리다.
Bloom의 음성 질의는 0인 비트를 만나면 바로 멈춰서 삽입보다 최대 3배 빨랐다(k가 클수록 차이가 큼).</li>
<li><b>Reservoir L의 건너뛰기 효과</b>: k=100에서 L은 {rs.loc[('L',100),'per_sec']/1e6:.1f}백만 건/초로 R({rs.loc[('R',100),'per_sec']/1e6:.1f}백만 건/초)의 {rs.loc[('L',100),'per_sec']/rs.loc[('R',100),'per_sec']:.1f}배였다.
k가 커질수록 교체가 잦아져 차이가 줄었다(k=100,000에서 {rs.loc[('L',100000),'per_sec']/rs.loc[('R',100000),'per_sec']:.1f}배).</li>
</ul>
</div>
""")

# ---------------------------------------------------------------- 9. 장단점
H.append(f"""
<div class="section">
<h1>9. 알고리즘별 장단점 분석</h1>
<table class="left small"><thead><tr><th style="width:14%">알고리즘</th><th>장점</th><th>단점</th><th style="width:22%">적합한 상황</th></tr></thead><tbody>
<tr><td><b>Bloom Filter</b></td><td>FN 0 보장(‘없다’는 답은 100% 정확), 메모리 대비 정확도가 지수적으로 좋아짐(9.6비트/원소 → 1%), 키 길이와 무관한 크기, 질의가 매우 빠름</td>
<td>FP 존재, 원소 삭제 불가(Counting BF 필요), n을 미리 알아야 함(넘치면 FPR 급증), 원소 목록을 꺼낼 수 없음, k를 잘못 정하면 오히려 악화</td>
<td>캐시/DB 조회 전 1차 필터, 중복 URL·이벤트 제거, ‘이미 본 콘텐츠’ 제외</td></tr>
<tr><td><b>Count-Min Sketch</b></td><td>키 수와 무관한 고정 메모리, 과대추정만 하므로 상한으로 해석 가능, 병합 가능(같은 해시면 표끼리 덧셈), CU로 정확도 대폭 개선, 인기 항목에 매우 정확</td>
<td>드문 항목의 상대오차가 매우 큼, 과소추정 불가(편향), 항목 목록 자체는 저장 안 함(Top-K를 뽑으려면 힙 병행), 같은 메모리에서 w·d 배분을 잘해야 함</td>
<td>인기 검색어·상품·URL 집계, Heavy Hitter·DDoS 탐지, 대규모 키 공간의 빈도</td></tr>
<tr><td><b>HyperLogLog</b></td><td>4 KB로 수십억 개까지 1~2% 오차, 카디널리티와 무관한 메모리, 병합(합집합) 가능 → 일별 HLL로 주간·월간 UV 계산, 원소당 해시 1번으로 빠름</td>
<td>작은 카디널리티에서는 보정이 필수이고 전환 구간 편향, 교집합·삭제 불가, 개별 원소 질의 불가, 오차가 확률적(최악 보장 아님)</td>
<td>DAU/UV, 고유 IP·검색어 수, 분산 시스템의 고유 수 집계</td></tr>
<tr><td><b>Reservoir Sampling</b></td><td>스트림 길이를 몰라도 정확히 균등, 표본으로 <b>어떤 질의든</b> 사후 분석 가능(분포·평균·조건별 집계), 구현이 가장 간단, L은 매우 빠름</td>
<td>메모리가 k에 비례, 오차가 1/√k로 느리게 줄어듦, 드문 사건(희귀 항목)은 표본에 잘 안 잡힘, 빈도·고유 수 같은 전체 집계에는 부적합</td>
<td>로그 표본 추출, A/B 테스트·품질 점검, 모델 학습용 데이터 샘플링</td></tr>
</tbody></table>
<p>네 알고리즘은 서로 대체재가 아니라 <b>답하는 질문이 다르다</b>. 포함 여부는 Bloom, 빈도는 CMS, 고유 수는 HLL, 범용 분석용 표본은 Reservoir다.
공통적으로 ‘정확한 답을 포기하고 오차 보장을 받는 대신 메모리를 수십~수만 배 절약’하는 구조이며,
그 교환 비율은 Bloom(지수적) &gt; CMS(1/w) &gt; HLL·Reservoir(1/√m) 순으로 유리했다.</p>
</div>
""")

# ---------------------------------------------------------------- 10. 결론
H.append(f"""
<div class="section">
<h1>10. 결론 — 최종 분석 질문</h1>
<div class="ans"><div class="qq">Q1. 정확도와 메모리 사이에는 어떤 trade-off가 있었는가?</div>
<p>{q1}</p>
<p>구체적으로 ① Bloom: 2 MB(16비트/원소)에서 FPR {pct(bf_best.fpr.min(),3)}, 250 KB(2비트/원소)에서 {pct(bf_best.fpr.max(),1)}.
② CMS: 메모리 4 KB(w=256, d=4) MAE {cms_w.loc[256,'mae']:.0f}건 → 128 KB(w=8192) {cms_w.loc[8192,'mae']:.1f}건.
③ HLL: 16 B에서 오차 ~25%, 4 KB에서 ~1.3%, 64 KB에서 0.1~0.5%.
④ Reservoir: k=100에서 TVD ~7%, k=100,000에서 ~0.2%.
<b>메모리를 더 쓰면 항상 정확해지지만, 같은 정확도를 얻는 비용은 알고리즘 구조가 정한다</b>는 것이 핵심 결론이다.</p></div>

<div class="ans"><div class="qq">Q2. 파라미터 증가가 항상 성능 향상으로 이어졌는가?</div>
<p>{q2}</p>
<p>정리하면, <b>‘메모리 자체(m, w, 2<sup>p</sup>, k)를 늘리는 것’은 정확도를 높였지만</b>,
<b>‘메모리를 어떻게 쓰는지 정하는 파라미터’(Bloom의 k, CMS의 d)에는 최적점</b>이 있어 무작정 늘리면 정확도와 속도가 모두 나빠졌다.
또 HLL처럼 파라미터를 키우면 알고리즘이 다른 영역(소범위)으로 들어가 <b>보정 로직이 있어야만</b> 이득을 보는 경우도 있었다.</p></div>

<div class="ans"><div class="qq">Q3. 어떤 알고리즘이 가장 실용적이라고 판단되는가?</div>
<p>{q3}</p>
<p>근거는 세 가지다. ① 메모리 대비 효용이 가장 크다: 4 KB가 {kb(mh['mem_exact_peak'])}를 대체했다.
② 파라미터가 p 하나뿐이고 데이터 크기를 미리 알 필요가 없다. Bloom은 n을 미리 정해야 하고 CMS는 w·d 배분이 필요하다.
③ 병합 가능성 덕분에 분산 처리·기간별 집계에 바로 쓸 수 있다.
실제로 Redis(PFADD/PFCOUNT), Google BigQuery·Spark(approx_count_distinct), Presto 등 주요 시스템이 기본 기능으로 제공한다.
Bloom Filter는 FN 0 보장과 빠른 질의로 2위지만, 원소 수를 미리 알아야 하고 넘치면 성능이 급격히 나빠진다는 운영상 제약이 있다.</p></div>

<div class="ans"><div class="qq">Q4. 실제 서비스 로그 분석에 적용한다면 어떤 알고리즘을 선택할 것인가?</div>
<p>{q4}</p>
{table([
    ["일간/월간 순방문자(DAU·MAU), 고유 검색어 수", "HyperLogLog (p=14, 16 KB)", "일별 HLL을 병합하면 주간·월간 UV가 바로 나옴, 오차 0.8%"],
    ["실시간 인기 콘텐츠 Top-N, 비정상 트래픽 IP", "Count-Min Sketch + CU + Top-K 힙", "Heavy Hitter에 매우 정확(본 실험 CU 기준 상위 100편 상대오차 0.01% 미만)"],
    ["중복 이벤트 제거, 이미 본 추천 제외", "Bloom Filter (1% 목표, 9.6비트/원소)", "FN 0 → 새 이벤트를 놓치지 않음, 메모리 1/60"],
    ["원본 로그 품질 점검·장애 분석·학습 데이터 추출", "Reservoir Sampling (Algorithm L)", "길이를 몰라도 균등 표본, 임의 사후 분석 가능"],
], ["분석 목적", "선택", "이유 (본 실험 근거)"], "left small")}
</div>

<h2>한계 및 개선 방향</h2>
<ul>
<li>Python 단일 스레드 구현이라 절대 처리 속도는 C 기반 set/dict보다 느렸다. numpy 벡터화, Cython, 또는 PySpark의 분산 처리로 개선할 수 있다.</li>
<li>HLL은 해시 seed 5개, Reservoir는 난수 seed 10개 반복으로 오차 분포를 추정했다. 반복을 늘리면 곡선이 더 매끄러워진다. HLL++의 편향 보정과 희소 표현은 구현하지 않았다.</li>
<li>CMS 실험의 키 공간(3,706편)이 작아 메모리 절감 효과가 작게 나타났다. URL·IP처럼 키가 수백만 개인 스트림에서 추가 검증이 필요하다.</li>
<li>Bloom Filter는 삭제가 필요한 경우를 다루지 않았다. Counting Bloom Filter와 Cuckoo Filter로 확장할 수 있다.</li>
</ul>
</div>

<div class="section">
<h1>부록. 재현 방법 및 코드 구조</h1>
<p>소스코드: <b>{STUDENT['github']}</b></p>
<pre>pip install -r requirements.txt
python data/prepare_data.py        # MovieLens 1M 다운로드 → data/ratings_stream.dat (시간순 정렬)
python tests/test_algorithms.py    # 정합성 테스트 5종
python src/experiments.py          # 본 실험 + 파라미터 비교 (2코어 기준 약 15분, FORCE_RERUN=1 로 재계산)
python src/figures.py              # 그림 8종
python report/build_report.py      # 이 PDF 생성</pre>
{table([
    ["data/prepare_data.py", "데이터 다운로드(공식 → 실패 시 미러), 시간순 정렬 스트림 파일 생성"],
    ["src/stream.py", "한 줄씩 읽는 events() 제너레이터, 알고리즘별 키 함수"],
    ["src/algorithms.py", "BloomFilter / CountMinSketch / HyperLogLog / ReservoirR / ReservoirL"],
    ["src/experiments.py", "Ground Truth, 본 실험(main_*.json), 파라미터 비교(sweep_*.csv)"],
    ["src/figures.py", "outputs/figures/*.png"],
    ["tests/test_algorithms.py", "정합성 테스트"],
    ["outputs/tables, outputs/figures", "모든 실험 결과(JSON/CSV)와 그림"],
], ["파일", "내용"], "left small")}
<p>실험 결과 파일이 저장소에 포함되어 있어 <code>figures.py</code>와 <code>build_report.py</code>만 실행해도 이 보고서가 그대로 재현된다.
시간 측정값은 실행 환경에 따라 달라지지만, 정확도 결과는 시드 고정으로 동일하게 재현된다.</p>
</div>
""")

html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(H)}</body></html>"
HTML(string=html, base_url=str(ROOT)).write_pdf(OUT / "Streaming_Algorithms_Report.pdf")
print("saved:", OUT / "Streaming_Algorithms_Report.pdf")
