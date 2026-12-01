# 스트리밍 알고리즘 4종 구현 및 정확도·메모리 트레이드오프 분석

MovieLens 1M 평점 이벤트 **1,000,209건**을 시간순 로그 스트림으로 한 줄씩 처리하면서
**Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling**을 직접 구현하고
Ground Truth(set/dict/전체 저장)와 정확도·메모리·처리 시간을 비교한 과제입니다.

보고서: [`report/Streaming_Algorithms_Report.pdf`](report/Streaming_Algorithms_Report.pdf)

## 핵심 결과 (본 실험)

| 알고리즘 | 파라미터 | 정확도 | 메모리 (스트리밍 vs 정확) |
|---|---|---|---|
| Bloom Filter | m/n=9.6, k=7 | FPR 1.002% (이론 1.004%), FN 0 | 1.2 MB vs set 73.0 MB |
| Count-Min Sketch | w=2719, d=5 | 평균 절대오차 14.6건 (Conservative Update 4.2건), 상한 εN 초과 0 | 79.9 KB vs dict 336.7 KB |
| HyperLogLog | p=12 (4 KB) | 100만 고유 쌍 상대오차 −1.01% | 27.0 KB vs set 73.0 MB |
| Reservoir (Algorithm L) | k=10,000 | 평점 분포 TVD 1.01%, 시간 균등성 χ²=7.2 | 929.5 KB vs 전체 154.2 MB |

- 메모리–정확도: Bloom은 원소당 ~4.8비트마다 FPR 1/10(지수적), CMS 오차 ∝ 1/w, HLL·Reservoir 오차 ∝ 1/√메모리
- 파라미터 증가 ≠ 성능 향상: Bloom k의 U자형 FPR, 같은 메모리에서 CMS depth 과다, HLL 소범위 보정 없이 p 증가 시 오차 폭증
- 파라미터 비교 실험: Bloom 70 / CMS 96 / HLL 260 / Reservoir 80개 설정

## 구조

```
├── data/prepare_data.py        # MovieLens 1M 다운로드 → 시간순 스트림 파일 (데이터는 재배포 제한으로 미포함)
├── src/
│   ├── stream.py               # 한 줄씩 읽는 events() 제너레이터, 알고리즘별 키
│   ├── algorithms.py           # BloomFilter / CountMinSketch / HyperLogLog / ReservoirR / ReservoirL (직접 구현)
│   ├── experiments.py          # Ground Truth, 본 실험, 파라미터 비교 → outputs/tables
│   └── figures.py              # outputs/figures
├── tests/test_algorithms.py    # 정합성 테스트 5종
├── outputs/                    # 실험 결과 JSON/CSV, 그림
└── report/                     # PDF 보고서와 생성 스크립트
```

## 실행

```bash
pip install -r requirements.txt
python data/prepare_data.py
python tests/test_algorithms.py
python src/experiments.py        # 결과 캐시 재사용, FORCE_RERUN=1 로 전체 재계산 (2코어 약 15분)
python src/figures.py
python report/build_report.py
```

해시 함수만 `mmh3`(MurmurHash3)를 사용하고 자료구조·갱신·질의 로직은 모두 직접 구현했습니다.
환경: Python 3.13, Intel Xeon 2.3GHz × 2코어, 8GB RAM.
