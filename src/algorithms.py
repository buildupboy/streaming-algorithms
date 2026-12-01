"""스트리밍 알고리즘 4종 — 외부 라이브러리 없이 직접 구현 (해시 함수만 mmh3 사용).

해시: MurmurHash3 x64 128-bit (mmh3.hash64 → 두 개의 64-bit 값 h1, h2).
여러 개의 해시 함수가 필요한 Bloom Filter / Count-Min Sketch 는
Kirsch–Mitzenmacher 기법  g_i(x) = h1(x) + i·h2(x)  (mod m) 로 k개의 해시를 만든다.
(해시 2번 계산으로 k개를 만들어도 Bloom Filter의 FPR이 점근적으로 같다는 것이 증명되어 있다.)
"""
import math
import random
from array import array

import mmh3

MASK64 = (1 << 64) - 1


def hash2(key: bytes, seed: int = 0):
    """64-bit 해시 두 개 (부호 없는 정수)."""
    return mmh3.hash64(key, seed, signed=False)


# ===========================================================================
# 1. Bloom Filter — 원소 포함 여부 근사 판정 (False Negative 없음, False Positive 있음)
# ===========================================================================
class BloomFilter:
    def __init__(self, m_bits: int, k: int, seed: int = 0):
        self.m = int(m_bits)
        self.k = int(k)
        self.seed = seed
        self.bits = bytearray((self.m + 7) // 8)      # m 비트 배열
        self.n_added = 0

    @classmethod
    def optimal(cls, n: int, p: float, seed: int = 0):
        """원소 n개, 목표 오탐률 p 에 대한 최적 m, k:  m = -n ln p / (ln2)^2,  k = (m/n) ln2"""
        m = math.ceil(-n * math.log(p) / (math.log(2) ** 2))
        k = max(1, round(m / n * math.log(2)))
        return cls(m, k, seed)

    def _indexes(self, key: bytes):
        h1, h2 = hash2(key, self.seed)
        m = self.m
        for i in range(self.k):
            yield (h1 + i * h2) % m

    def add(self, key: bytes):
        bits = self.bits
        h1, h2 = hash2(key, self.seed)
        m = self.m
        for i in range(self.k):
            idx = (h1 + i * h2) % m
            bits[idx >> 3] |= 1 << (idx & 7)
        self.n_added += 1

    def __contains__(self, key: bytes) -> bool:
        bits = self.bits
        h1, h2 = hash2(key, self.seed)
        m = self.m
        for i in range(self.k):
            idx = (h1 + i * h2) % m
            if not bits[idx >> 3] & (1 << (idx & 7)):
                return False                      # 하나라도 0이면 '확실히 없음'
        return True                               # 모두 1이면 '아마 있음'

    def theoretical_fpr(self, n=None):
        n = self.n_added if n is None else n
        return (1 - math.exp(-self.k * n / self.m)) ** self.k

    def fill_ratio(self):
        return sum(bin(b).count("1") for b in self.bits) / self.m

    def memory_bytes(self):
        return len(self.bits)


# ===========================================================================
# 2. Count-Min Sketch — 항목별 빈도 근사 (항상 과대추정, 오차 ≤ εN 확률 ≥ 1-δ)
# ===========================================================================
class CountMinSketch:
    """width w, depth d 의 2차원 카운터 표.  ε = e/w,  δ = e^{-d}.
    conservative=True 이면 Conservative Update(최솟값 행만 올림) — 과대추정을 줄이는 확장 기법."""

    def __init__(self, width: int, depth: int, conservative: bool = False, seed: int = 0):
        self.w = int(width)
        self.d = int(depth)
        self.conservative = conservative
        self.seed = seed
        self.table = [array("I", bytes(4 * self.w)) for _ in range(self.d)]   # 32-bit 카운터
        self.N = 0

    @classmethod
    def from_error(cls, eps: float, delta: float, **kw):
        return cls(math.ceil(math.e / eps), math.ceil(math.log(1 / delta)), **kw)

    def _cols(self, key: bytes):
        h1, h2 = hash2(key, self.seed)
        w = self.w
        return [(h1 + i * h2) % w for i in range(self.d)]

    def add(self, key: bytes, c: int = 1):
        cols = self._cols(key)
        t = self.table
        if self.conservative:
            new = min(t[i][j] for i, j in enumerate(cols)) + c
            for i, j in enumerate(cols):
                if t[i][j] < new:
                    t[i][j] = new
        else:
            for i, j in enumerate(cols):
                t[i][j] += c
        self.N += c

    def estimate(self, key: bytes) -> int:
        t = self.table
        return min(t[i][j] for i, j in enumerate(self._cols(key)))

    @property
    def epsilon(self):
        return math.e / self.w

    @property
    def delta(self):
        return math.exp(-self.d)

    def memory_bytes(self):
        return self.w * self.d * 4


# ===========================================================================
# 3. HyperLogLog — 고유 원소 수 근사 (표준오차 ≈ 1.04/√m)
# ===========================================================================
class HyperLogLog:
    """m = 2^p 개 레지스터. 해시 상위 p비트 = 레지스터 번호, 나머지 비트의 '선행 0 개수 + 1' 의 최댓값을 저장."""

    def __init__(self, p: int, seed: int = 0):
        assert 4 <= p <= 18
        self.p = p
        self.m = 1 << p
        self.seed = seed
        self.reg = bytearray(self.m)
        self.rest_bits = 64 - p
        self.rest_mask = (1 << self.rest_bits) - 1
        m = self.m
        self.alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(m, 0.7213 / (1 + 1.079 / m))

    def add(self, key: bytes):
        x = mmh3.hash64(key, self.seed, signed=False)[0]
        j = x >> self.rest_bits                      # 상위 p 비트 → 버킷
        w = x & self.rest_mask                       # 나머지 64-p 비트
        rho = self.rest_bits - w.bit_length() + 1    # 선행 0 개수 + 1
        if rho > self.reg[j]:
            self.reg[j] = rho

    def add_hash(self, x: int):
        """이미 계산된 64-bit 해시로 갱신 (같은 해시로 여러 p를 동시에 실험할 때 사용)."""
        j = x >> self.rest_bits
        rho = self.rest_bits - (x & self.rest_mask).bit_length() + 1
        if rho > self.reg[j]:
            self.reg[j] = rho

    def raw_estimate(self):
        return self.alpha * self.m * self.m / sum(2.0 ** -r for r in self.reg)

    def count(self, small_range_correction: bool = True):
        E = self.raw_estimate()
        if small_range_correction and E <= 2.5 * self.m:
            V = self.reg.count(0)
            if V > 0:
                return self.m * math.log(self.m / V)    # Linear Counting
        return E                                        # 64-bit 해시 → 대범위 보정 불필요

    def merge(self, other):
        self.reg = bytearray(max(a, b) for a, b in zip(self.reg, other.reg))

    @property
    def std_error(self):
        return 1.04 / math.sqrt(self.m)

    def memory_bytes(self):
        return self.m   # 레지스터 1개 = 1바이트 (이론상 6비트면 충분: m*6/8 바이트)


# ===========================================================================
# 4. Reservoir Sampling — 길이를 모르는 스트림에서 k개 균등 표본
# ===========================================================================
class ReservoirR:
    """Algorithm R (Vitter, 1985): i번째 원소를 확률 k/i 로 표본의 무작위 위치에 교체."""

    def __init__(self, k: int, seed: int = 0):
        self.k = k
        self.rng = random.Random(seed)
        self.sample = []
        self.n = 0

    def add(self, item):
        self.n += 1
        if self.n <= self.k:
            self.sample.append(item)
        else:
            j = self.rng.randrange(self.n)       # 0 ≤ j < n
            if j < self.k:
                self.sample[j] = item

    def memory_items(self):
        return len(self.sample)


class ReservoirL:
    """Algorithm L (Li, 1994): 다음 교체 위치까지 '건너뛸 개수'를 기하분포로 뽑아
    대부분의 원소에서 난수를 생성하지 않는다 → 기대 난수 호출 O(k(1+log(N/k)))."""

    def __init__(self, k: int, seed: int = 0):
        self.k = k
        self.rng = random.Random(seed)
        self.sample = []
        self.n = 0
        self.next_i = None
        self.W = None

    def _skip(self):
        """다음 교체까지의 간격 (기하분포)."""
        return math.floor(math.log(self.rng.random()) / math.log(1 - self.W)) + 1

    def add(self, item):
        self.n += 1
        if self.n <= self.k:
            self.sample.append(item)
            if self.n == self.k:                                  # 표본이 다 찬 시점
                self.W = math.exp(math.log(self.rng.random()) / self.k)
                self.next_i = self.k + self._skip()
            return
        if self.n == self.next_i:                                 # 건너뛰기가 끝난 원소만 처리
            self.sample[self.rng.randrange(self.k)] = item
            self.W *= math.exp(math.log(self.rng.random()) / self.k)
            self.next_i += self._skip()

    def memory_items(self):
        return len(self.sample)
