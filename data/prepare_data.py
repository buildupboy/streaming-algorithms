"""MovieLens 1M 평점 데이터를 '시간순 이벤트 스트림' 파일로 준비한다.

    python data/prepare_data.py

1) 공식 배포본(grouplens) ml-1m.zip 의 ratings.dat 을 내려받고,
   실패하면 GitHub에 공개된 동일 데이터 사본(CSV)을 사용한다.
2) 타임스탬프 기준으로 정렬해 data/ratings_stream.dat 으로 저장한다.
   형식: UserID::MovieID::Rating::Timestamp  (원본 ratings.dat 과 동일, 한 줄 = 이벤트 1건)

MovieLens 라이선스상 데이터 재배포가 제한되므로 데이터 파일은 저장소에 포함하지 않고 이 스크립트로 받는다.
"""
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "ratings_stream.dat"
OFFICIAL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
MIRROR = "https://raw.githubusercontent.com/khanhnamle1994/movielens/master/ratings.csv"


def from_official():
    raw = urllib.request.urlopen(OFFICIAL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read("ml-1m/ratings.dat").decode("latin-1")
    for line in text.splitlines():
        u, m, r, t = line.split("::")
        yield int(u), int(m), int(r), int(t)


def from_mirror():
    text = urllib.request.urlopen(MIRROR, timeout=120).read().decode("utf-8")
    rd = csv.reader(io.StringIO(text), delimiter="\t")
    next(rd)
    for row in rd:
        _, u, m, r, t = row[:5]
        yield int(u), int(m), int(r), int(t)


def main():
    try:
        rows = list(from_official())
        src = "official"
    except Exception as e:  # noqa: BLE001
        print("공식 배포본 다운로드 실패 → 미러 사용:", e)
        rows = list(from_mirror())
        src = "mirror"
    assert len(rows) == 1_000_209, len(rows)
    rows.sort(key=lambda x: (x[3], x[0], x[1]))   # 시간순(동일 시각은 user, movie 순)
    with open(OUT, "w") as f:
        for u, m, r, t in rows:
            f.write(f"{u}::{m}::{r}::{t}\n")
    print(f"[{src}] {len(rows):,} events → {OUT}")


if __name__ == "__main__":
    main()
