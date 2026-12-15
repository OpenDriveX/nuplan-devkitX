"""High-precision arbitrary-precision math/linalg/quadrature oracle backed by ``python-flint`` (FLINT/Arb).

Drop-in replacement for ``mpmath`` in test oracles, providing fast C/FLINT
arbitrary-precision arithmetic (``flint.arb`` / ``flint.arb_mat``).
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Iterable, Iterator, List, Sequence, Tuple, Union

import flint


class _CtxProxy:
    @property
    def dps(self) -> int:
        return int(flint.ctx.dps)

    @dps.setter
    def dps(self, val: int) -> None:
        flint.ctx.dps = int(val)


mp = _CtxProxy()


def _raw_arb(x: Any) -> flint.arb:
    if isinstance(x, ArbFloat):
        return x._v
    if isinstance(x, flint.arb):
        return x
    if isinstance(x, _PiProxy):
        return flint.arb.pi().mid()
    if isinstance(x, str):
        return flint.arb(x).mid()
    if isinstance(x, (int, float)):
        return flint.arb(x).mid()
    return flint.arb(float(x)).mid()


def _arb_trunc_quotient(x: flint.arb, y: flint.arb) -> flint.arb:
    """Exact high-precision trunc(x / y) using FLINT arb floor/ceil (safe even for |x|=1e308)."""
    q = (x / y).mid()
    qf = float(q)
    if not math.isfinite(qf):
        return flint.arb(0)
    if qf >= 0.0:
        return q.floor().mid()
    return q.ceil().mid()


def _arb_fmod(x: flint.arb, y: flint.arb) -> flint.arb:
    q = _arb_trunc_quotient(x, y)
    rem = (x - q * y).mid()
    ay = abs(y).mid()
    for _ in range(4):
        if float(abs(rem)) < float(ay):
            break
        if float(rem) > 0.0:
            rem = (rem - ay).mid()
        else:
            rem = (rem + ay).mid()
    return rem


def _arb_mod(x: flint.arb, y: flint.arb) -> flint.arb:
    """Python-style Euclidean modulo x % y matching mpmath.mpf.__mod__."""
    q = (x / y).mid().floor().mid()
    rem = (x - q * y).mid()
    ay = abs(y).mid()
    for _ in range(4):
        rf = float(rem)
        if float(y) > 0.0:
            if 0.0 <= rf < float(ay):
                break
            rem = (rem + ay if rf < 0.0 else rem - ay).mid()
        else:
            if -float(ay) < rf <= 0.0:
                break
            rem = (rem - ay if rf > 0.0 else rem + ay).mid()
    return rem


class ArbFloat:
    """Midpoint-projected arbitrary-precision scalar backed by ``flint.arb``."""

    __slots__ = ("_v",)

    def __init__(self, val: Any) -> None:
        self._v = _raw_arb(val)

    def __float__(self) -> float:
        return float(self._v)

    def __int__(self) -> int:
        return int(float(self._v))

    def __abs__(self) -> ArbFloat:
        return ArbFloat(abs(self._v).mid())

    def __neg__(self) -> ArbFloat:
        return ArbFloat((-self._v).mid())

    def __pos__(self) -> ArbFloat:
        return self

    def __add__(self, other: Any) -> ArbFloat:
        return ArbFloat((self._v + _raw_arb(other)).mid())

    def __radd__(self, other: Any) -> ArbFloat:
        return ArbFloat((_raw_arb(other) + self._v).mid())

    def __sub__(self, other: Any) -> ArbFloat:
        return ArbFloat((self._v - _raw_arb(other)).mid())

    def __rsub__(self, other: Any) -> ArbFloat:
        return ArbFloat((_raw_arb(other) - self._v).mid())

    def __mul__(self, other: Any) -> Any:
        if isinstance(other, ArbMatrix):
            return other.__rmul__(self)
        return ArbFloat((self._v * _raw_arb(other)).mid())

    def __rmul__(self, other: Any) -> ArbFloat:
        return ArbFloat((_raw_arb(other) * self._v).mid())

    def __truediv__(self, other: Any) -> ArbFloat:
        return ArbFloat((self._v / _raw_arb(other)).mid())

    def __rtruediv__(self, other: Any) -> ArbFloat:
        return ArbFloat((_raw_arb(other) / self._v).mid())

    def __pow__(self, other: Any) -> ArbFloat:
        if isinstance(other, int):
            return ArbFloat((self._v**other).mid())
        return ArbFloat((self._v ** _raw_arb(other)).mid())

    def __rpow__(self, other: Any) -> ArbFloat:
        return ArbFloat((_raw_arb(other) ** self._v).mid())

    def __mod__(self, other: Any) -> ArbFloat:
        return ArbFloat(_arb_mod(self._v, _raw_arb(other)))

    def __rmod__(self, other: Any) -> ArbFloat:
        return ArbFloat(_arb_mod(_raw_arb(other), self._v))

    def _cmp_diff(self, other: Any) -> float:
        return float((self._v - _raw_arb(other)).mid())

    def __lt__(self, other: Any) -> bool:
        return self._cmp_diff(other) < 0.0

    def __le__(self, other: Any) -> bool:
        return self._cmp_diff(other) <= 0.0

    def __gt__(self, other: Any) -> bool:
        return self._cmp_diff(other) > 0.0

    def __ge__(self, other: Any) -> bool:
        return self._cmp_diff(other) >= 0.0

    def __eq__(self, other: object) -> bool:
        try:
            return self._cmp_diff(other) == 0.0
        except Exception:
            return False

    def __repr__(self) -> str:
        return f"ArbFloat({self._v!r})"


class _PiProxy:
    def _val(self) -> ArbFloat:
        return ArbFloat(flint.arb.pi().mid())

    def __float__(self) -> float:
        return float(self._val())

    def __mul__(self, other: Any) -> ArbFloat:
        return self._val() * other

    def __rmul__(self, other: Any) -> ArbFloat:
        return other * self._val()

    def __truediv__(self, other: Any) -> ArbFloat:
        return self._val() / other

    def __rtruediv__(self, other: Any) -> ArbFloat:
        return other / self._val()

    def __add__(self, other: Any) -> ArbFloat:
        return self._val() + other

    def __radd__(self, other: Any) -> ArbFloat:
        return other + self._val()

    def __sub__(self, other: Any) -> ArbFloat:
        return self._val() - other

    def __rsub__(self, other: Any) -> ArbFloat:
        return other - self._val()

    def __neg__(self) -> ArbFloat:
        return -self._val()


pi = _PiProxy()
inf = ArbFloat("inf")


def mpf(x: Any) -> ArbFloat:
    return ArbFloat(x)


@contextlib.contextmanager
def workdps(dps: int) -> Iterator[None]:
    prev = int(flint.ctx.dps)
    flint.ctx.dps = int(dps)
    try:
        yield
    finally:
        flint.ctx.dps = prev


def cos(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).cos().mid())


def sin(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).sin().mid())


def tan(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).tan().mid())


def exp(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).exp().mid())


def expm1(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).expm1().mid())


def log(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).log().mid())


def log1p(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).log1p().mid())


def sqrt(x: Any) -> ArbFloat:
    return ArbFloat(_raw_arb(x).sqrt().mid())


def atan2(y: Any, x: Any) -> ArbFloat:
    return ArbFloat(flint.arb.atan2(_raw_arb(y), _raw_arb(x)).mid())


def hypot(a: Any, b: Any) -> ArbFloat:
    aa, bb = _raw_arb(a), _raw_arb(b)
    return ArbFloat((aa * aa + bb * bb).sqrt().mid())


def factorial(n: int) -> ArbFloat:
    return ArbFloat(math.factorial(int(n)))


def fsum(vals: Iterable[Any]) -> ArbFloat:
    acc = flint.arb(0)
    for v in vals:
        acc += _raw_arb(v)
    return ArbFloat(acc.mid())


def fmod(x: Any, y: Any) -> ArbFloat:
    return ArbFloat(_arb_fmod(_raw_arb(x), _raw_arb(y)))


class ArbMatrix:
    """Thin mutable matrix wrapper over ``flint.arb_mat`` matching ``mpmath.matrix`` indexing."""

    def __init__(self, data: Union[flint.arb_mat, Sequence[Sequence[Any]]]) -> None:
        if isinstance(data, flint.arb_mat):
            self._m = data
        else:
            rows = [[_raw_arb(v) for v in row] for row in data]
            self._m = flint.arb_mat(rows)

    @property
    def rows(self) -> int:
        return int(self._m.nrows())

    @property
    def cols(self) -> int:
        return int(self._m.ncols())

    @property
    def T(self) -> ArbMatrix:
        return ArbMatrix(self._m.transpose())

    def __getitem__(self, idx: Union[int, Tuple[int, int]]) -> ArbFloat:
        if isinstance(idx, tuple):
            return ArbFloat(self._m[idx[0], idx[1]])
        if self.cols == 1:
            return ArbFloat(self._m[idx, 0])
        return ArbFloat(self._m[0, idx])

    def __setitem__(self, idx: Union[int, Tuple[int, int]], val: Any) -> None:
        v = _raw_arb(val)
        if isinstance(idx, tuple):
            self._m[idx[0], idx[1]] = v
        elif self.cols == 1:
            self._m[idx, 0] = v
        else:
            self._m[0, idx] = v

    def __add__(self, other: ArbMatrix) -> ArbMatrix:
        return ArbMatrix(self._m + other._m)

    def __sub__(self, other: ArbMatrix) -> ArbMatrix:
        return ArbMatrix(self._m - other._m)

    def __neg__(self) -> ArbMatrix:
        return ArbMatrix(-self._m)

    def __mul__(self, other: Any) -> ArbMatrix:
        if isinstance(other, ArbMatrix):
            return ArbMatrix(self._m * other._m)
        return ArbMatrix(self._m * _raw_arb(other))

    def __rmul__(self, other: Any) -> ArbMatrix:
        return ArbMatrix(_raw_arb(other) * self._m)

    def __truediv__(self, other: Any) -> ArbMatrix:
        return ArbMatrix(self._m / _raw_arb(other))

    def __pow__(self, exp: int) -> ArbMatrix:
        if exp == -1:
            return ArbMatrix(self._m.inv())
        if exp == 0:
            return eye(self.rows)
        if exp > 0:
            res = eye(self.rows)._m
            base = self._m
            n = int(exp)
            while n > 0:
                if n & 1:
                    res = res * base
                base = base * base
                n >>= 1
            return ArbMatrix(res)
        return ArbMatrix(self._m.inv()) ** (-exp)


def matrix(data: Sequence[Any]) -> ArbMatrix:
    if len(data) == 0:
        return ArbMatrix(flint.arb_mat(0, 0))
    if isinstance(data[0], (list, tuple)):
        return ArbMatrix(data)
    return ArbMatrix([[v] for v in data])


def zeros(r: int, c: int | None = None) -> ArbMatrix:
    cc = r if c is None else c
    return ArbMatrix(flint.arb_mat(int(r), int(cc)))


def eye(n: int) -> ArbMatrix:
    m = flint.arb_mat(int(n), int(n))
    one = flint.arb(1)
    for i in range(int(n)):
        m[i, i] = one
    return ArbMatrix(m)


def diag(vals: Sequence[Any]) -> ArbMatrix:
    n = len(vals)
    m = flint.arb_mat(n, n)
    for i, v in enumerate(vals):
        m[i, i] = _raw_arb(v)
    return ArbMatrix(m)


def lu_solve(a: ArbMatrix, b: ArbMatrix) -> ArbMatrix:
    return ArbMatrix(a._m.solve(b._m))


_GL_CACHE: dict[Tuple[int, int], Tuple[List[ArbFloat], List[ArbFloat]]] = {}


def _gl_nodes_weights(n: int) -> Tuple[List[ArbFloat], List[ArbFloat]]:
    dps = int(flint.ctx.dps)
    key = (n, dps)
    cached = _GL_CACHE.get(key)
    if cached is not None:
        return cached
    with workdps(dps + 15):
        xs: List[ArbFloat] = []
        ws: List[ArbFloat] = []
        for i in range(1, n + 1):
            x = cos(pi * mpf(i - 0.25) / mpf(n + 0.5))
            for _ in range(12):
                p0 = mpf(1)
                p1 = x
                for k in range(2, n + 1):
                    p2 = (mpf(2 * k - 1) * x * p1 - mpf(k - 1) * p0) / mpf(k)
                    p0, p1 = p1, p2
                dp = mpf(n) * (x * p1 - p0) / (x * x - mpf(1))
                dx = p1 / dp
                x = x - dx
                if float(abs(dx)) < 10.0 ** (-(dps + 8)):
                    break
            p0 = mpf(1)
            p1 = x
            for k in range(2, n + 1):
                p2 = (mpf(2 * k - 1) * x * p1 - mpf(k - 1) * p0) / mpf(k)
                p0, p1 = p1, p2
            dp = mpf(n) * (x * p1 - p0) / (x * x - mpf(1))
            w = mpf(2) / ((mpf(1) - x * x) * dp * dp)
            xs.append(x)
            ws.append(w)
    res = ([ArbFloat(v._v) for v in xs], [ArbFloat(v._v) for v in ws])
    _GL_CACHE[key] = res
    return res


def quad(fn: Callable[[ArbFloat], Any], interval: Sequence[Any]) -> ArbFloat:
    """Adaptive Gauss-Legendre quadrature in arbitrary-precision FLINT/Arb arithmetic."""
    pts = [ArbFloat(v) for v in interval]
    total = mpf(0)
    dps = int(flint.ctx.dps)
    tol = 10.0 ** (-min(24, max(16, dps - 8)))
    xs8, ws8 = _gl_nodes_weights(8)
    xs16, ws16 = _gl_nodes_weights(16)
    half = mpf("0.5")

    def _eval_gl(a: ArbFloat, b: ArbFloat, xs: List[ArbFloat], ws: List[ArbFloat]) -> ArbFloat:
        mid = half * (a + b)
        rad = half * (b - a)
        acc = mpf(0)
        for xk, wk in zip(xs, ws):
            acc = acc + wk * ArbFloat(fn(mid + rad * xk))
        return rad * acc

    def _adapt(a: ArbFloat, b: ArbFloat, depth: int) -> ArbFloat:
        q8 = _eval_gl(a, b, xs8, ws8)
        q16 = _eval_gl(a, b, xs16, ws16)
        err = float(abs(q16 - q8))
        scale = max(1.0, float(abs(q16)))
        if err <= tol * scale or depth >= 8:
            return q16
        m = half * (a + b)
        return _adapt(a, m, depth + 1) + _adapt(m, b, depth + 1)

    for i in range(len(pts) - 1):
        if float(abs(pts[i + 1] - pts[i])) == 0.0:
            continue
        total = total + _adapt(pts[i], pts[i + 1], 0)
    return total


def findroot(fn: Callable[[ArbFloat], Any], x0: Any) -> ArbFloat:
    """Secant/bisection arbitrary-precision root finder in FLINT/Arb arithmetic."""
    dps = int(flint.ctx.dps)
    tol = 10.0 ** (-min(30, max(18, dps - 8)))
    if isinstance(x0, (list, tuple)) and len(x0) == 2:
        a = ArbFloat(x0[0])
        b = ArbFloat(x0[1])
        fa = ArbFloat(fn(a))
        for _ in range(200):
            m = mpf("0.5") * (a + b)
            fm = ArbFloat(fn(m))
            if float(abs(fm)) <= tol or float(abs(b - a)) <= tol * max(1.0, float(abs(m))):
                return m
            if float(fa) * float(fm) <= 0.0:
                b = m
            else:
                a, fa = m, fm
        return mpf("0.5") * (a + b)

    x_prev = ArbFloat(x0)
    step = mpf("1e-7") * (abs(x_prev) if float(abs(x_prev)) > 1.0 else mpf(1))
    x_curr = x_prev + step
    f_prev = ArbFloat(fn(x_prev))
    f_curr = ArbFloat(fn(x_curr))
    for _ in range(100):
        if float(abs(f_curr)) <= tol:
            return x_curr
        denom = f_curr - f_prev
        if float(abs(denom)) == 0.0:
            break
        dx = f_curr * (x_curr - x_prev) / denom
        x_next = x_curr - dx
        x_prev, f_prev = x_curr, f_curr
        x_curr = x_next
        f_curr = ArbFloat(fn(x_curr))
        if float(abs(dx)) <= tol * max(1.0, float(abs(x_curr))):
            return x_curr
    return x_curr
