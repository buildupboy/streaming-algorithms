"""데이터 스트림: 파일을 한 줄씩 읽어 이벤트를 하나씩 내보낸다 (전체를 메모리에 올리지 않음)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STREAM_PATH = ROOT / "data" / "ratings_stream.dat"
N_EVENTS = 1_000_209


def events(path=STREAM_PATH, limit=None):
    """(user, movie, rating, timestamp) 를 한 건씩 yield."""
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                return
            u, m, r, t = line.rstrip("\n").split("::")
            yield int(u), int(m), int(r), int(t)


# 알고리즘별 스트림 키 (bytes) — 해시 입력
def pair_key(u, m):          # Bloom Filter / HLL: (사용자, 영화) 평가 쌍
    return f"{u}:{m}".encode()


def movie_key(m):            # Count-Min Sketch: 영화별 평점 이벤트 빈도
    return str(m).encode()


def user_key(u):
    return str(u).encode()


def user_day_key(u, t):      # HLL: 사용자-일(user-day) = 일별 활성 세션
    return f"{u}:{t // 86400}".encode()
