"""Lightweight, zero-dependency drop-in Quaternion implementation replacing ``pyquaternion``.

Follows the scalar-first Hamilton convention ``q = [w, x, y, z]`` and preserves full API
compatibility with ``pyquaternion.Quaternion`` used across ``nuplan.database`` and
``nuplan.planning``.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt


class Quaternion:
    """Unit/general Hamilton quaternion ``q = w + xi + yj + zk`` stored as float64 ``[w, x, y, z]``."""

    __slots__ = ("q",)

    def __init__(
        self,
        *args: Any,
        scalar: Optional[float] = None,
        vector: Optional[Sequence[float]] = None,
        axis: Optional[Sequence[float]] = None,
        angle: Optional[float] = None,
        radians: Optional[float] = None,
        degrees: Optional[float] = None,
        matrix: Optional[npt.NDArray[Any]] = None,
        array: Optional[Sequence[float]] = None,
        w: Optional[float] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        real: Optional[float] = None,
        imaginary: Optional[Sequence[float]] = None,
    ) -> None:
        if len(args) == 4:
            self.q = np.array([float(args[0]), float(args[1]), float(args[2]), float(args[3])], dtype=np.float64)
            return
        if len(args) == 1:
            a0 = args[0]
            if isinstance(a0, Quaternion):
                self.q = a0.q.copy()
                return
            arr = np.asarray(a0, dtype=np.float64)
            if arr.ndim == 2 and arr.shape in ((3, 3), (4, 4)):
                self.q = self._from_matrix(arr)
                return
            arr = arr.reshape(-1)
            if arr.size != 4:
                raise ValueError(f"Expected 4 quaternion elements, got shape {arr.shape}")
            self.q = arr.copy()
            return
        if len(args) > 1:
            raise ValueError(f"Expected 0, 1, or 4 positional arguments, got {len(args)}")

        if matrix is not None:
            self.q = self._from_matrix(np.asarray(matrix, dtype=np.float64))
            return
        if axis is not None:
            ang = 0.0
            if radians is not None:
                ang = float(radians)
            elif angle is not None:
                ang = float(angle)
            elif degrees is not None:
                ang = math.radians(float(degrees))
            ax = np.asarray(axis, dtype=np.float64).reshape(-1)
            if ax.size != 3:
                raise ValueError("axis must have 3 elements")
            norm = float(np.linalg.norm(ax))
            if norm == 0.0:
                if ang == 0.0:
                    self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    return
                raise ZeroDivisionError("Cannot construct rotation quaternion around zero-length axis")
            ax = ax / norm
            half = 0.5 * ang
            s = math.sin(half)
            self.q = np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)
            return
        if array is not None:
            arr = np.asarray(array, dtype=np.float64).reshape(-1)
            if arr.size != 4:
                raise ValueError(f"Expected 4 elements in array, got {arr.size}")
            self.q = arr.copy()
            return
        if scalar is not None or vector is not None or real is not None or imaginary is not None:
            sc = float(scalar if scalar is not None else (real if real is not None else 0.0))
            vec_src = vector if vector is not None else (imaginary if imaginary is not None else (0.0, 0.0, 0.0))
            vec = np.asarray(vec_src, dtype=np.float64).reshape(-1)
            if vec.size != 3:
                raise ValueError("vector/imaginary must have 3 elements")
            self.q = np.array([sc, vec[0], vec[1], vec[2]], dtype=np.float64)
            return
        if any(v is not None for v in (w, x, y, z)):
            self.q = np.array(
                [
                    float(w) if w is not None else 0.0,
                    float(x) if x is not None else 0.0,
                    float(y) if y is not None else 0.0,
                    float(z) if z is not None else 0.0,
                ],
                dtype=np.float64,
            )
            return
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    @staticmethod
    def _from_matrix(mat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        if mat.shape == (4, 4):
            R = mat[:3, :3]
        elif mat.shape == (3, 3):
            R = mat
        else:
            raise ValueError(f"Rotation matrix must be 3x3 or 4x4, got {mat.shape}")
        # Shepperd's method (numerically stable for all rotations)
        tr = float(R[0, 0] + R[1, 1] + R[2, 2])
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        n = float(np.linalg.norm(q))
        return q / n if n > 0.0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _normalise(self) -> None:
        n = float(np.linalg.norm(self.q))
        if n > 0.0:
            self.q = self.q / n

    @property
    def elements(self) -> npt.NDArray[np.float64]:
        return self.q

    @property
    def w(self) -> float:
        return float(self.q[0])

    @property
    def x(self) -> float:
        return float(self.q[1])

    @property
    def y(self) -> float:
        return float(self.q[2])

    @property
    def z(self) -> float:
        return float(self.q[3])

    @property
    def scalar(self) -> float:
        return float(self.q[0])

    @property
    def real(self) -> float:
        return float(self.q[0])

    @property
    def vector(self) -> npt.NDArray[np.float64]:
        return self.q[1:4]

    @property
    def imaginary(self) -> npt.NDArray[np.float64]:
        return self.q[1:4]

    @property
    def norm(self) -> float:
        return float(np.linalg.norm(self.q))

    @property
    def magnitude(self) -> float:
        return self.norm

    @property
    def unit(self) -> Quaternion:
        n = self.norm
        return Quaternion(self.q / n if n > 0.0 else self.q.copy())

    @property
    def normalised(self) -> Quaternion:
        return self.unit

    @property
    def conjugate(self) -> Quaternion:
        return Quaternion(self.q[0], -self.q[1], -self.q[2], -self.q[3])

    @property
    def inverse(self) -> Quaternion:
        n2 = float(np.dot(self.q, self.q))
        if n2 == 0.0:
            raise ZeroDivisionError("Cannot invert a zero quaternion")
        return Quaternion(self.q[0] / n2, -self.q[1] / n2, -self.q[2] / n2, -self.q[3] / n2)

    @property
    def angle(self) -> float:
        u = self.unit
        vnorm = float(np.linalg.norm(u.q[1:4]))
        ang = 2.0 * math.atan2(vnorm, u.q[0])
        if ang > math.pi:
            ang -= 2.0 * math.pi
        return ang

    @property
    def radians(self) -> float:
        return self.angle

    @property
    def degrees(self) -> float:
        return math.degrees(self.angle)

    @property
    def axis(self) -> npt.NDArray[np.float64]:
        u = self.unit
        v = u.q[1:4]
        vnorm = float(np.linalg.norm(v))
        if vnorm < 1e-12:
            return np.array([0.0, 0.0, 0.0], dtype=np.float64)
        return v / vnorm

    @property
    def rotation_matrix(self) -> npt.NDArray[np.float64]:
        self._normalise()
        w, x, y, z = float(self.q[0]), float(self.q[1]), float(self.q[2]), float(self.q[3])
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    @property
    def transformation_matrix(self) -> npt.NDArray[np.float64]:
        tm = np.eye(4, dtype=np.float64)
        tm[:3, :3] = self.rotation_matrix
        return tm

    @property
    def yaw_pitch_roll(self) -> Tuple[float, float, float]:
        """Match ``pyquaternion.Quaternion.yaw_pitch_roll`` convention exactly."""
        self._normalise()
        w, x, y, z = float(self.q[0]), float(self.q[1]), float(self.q[2]), float(self.q[3])
        yaw = float(np.arctan2(2.0 * (w * z - x * y), 1.0 - 2.0 * (y * y + z * z)))
        pitch = float(np.arcsin(np.clip(2.0 * (w * y + z * x), -1.0, 1.0)))
        roll = float(np.arctan2(2.0 * (w * x - y * z), 1.0 - 2.0 * (x * x + y * y)))
        return yaw, pitch, roll

    def rotate(self, vector: Union[Sequence[float], npt.NDArray[Any]]) -> npt.NDArray[np.float64]:
        v = np.asarray(vector, dtype=np.float64)
        return self.rotation_matrix @ v

    def inverse_rotate(self, vector: Union[Sequence[float], npt.NDArray[Any]]) -> npt.NDArray[np.float64]:
        v = np.asarray(vector, dtype=np.float64)
        return self.rotation_matrix.T @ v

    @classmethod
    def slerp(cls, q0: Quaternion, q1: Quaternion, amount: float = 0.5) -> Quaternion:
        q0_u = q0.unit.q.copy()
        q1_u = q1.unit.q.copy()
        t = float(np.clip(amount, 0.0, 1.0))
        dot = float(np.dot(q0_u, q1_u))
        if dot < 0.0:
            q0_u = -q0_u
            dot = -dot
        if dot > 0.9995:
            qr = cls(q0_u + t * (q1_u - q0_u))
            qr._normalise()
            return qr
        theta_0 = math.acos(min(1.0, max(-1.0, dot)))
        sin_theta_0 = math.sin(theta_0)
        theta = theta_0 * t
        sin_theta = math.sin(theta)
        s0 = math.cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        qr = cls(s0 * q0_u + s1 * q1_u)
        qr._normalise()
        return qr

    @classmethod
    def random(cls) -> Quaternion:
        u1, u2, u3 = np.random.random(3)
        s1 = math.sqrt(1.0 - u1)
        s2 = math.sqrt(u1)
        t1 = 2.0 * math.pi * u2
        t2 = 2.0 * math.pi * u3
        return cls(s1 * math.sin(t1), s1 * math.cos(t1), s2 * math.sin(t2), s2 * math.cos(t2))

    def __mul__(self, other: Any) -> Quaternion:
        if isinstance(other, Quaternion):
            w1, x1, y1, z1 = self.q
            w2, x2, y2, z2 = other.q
            return Quaternion(
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )
        if isinstance(other, (int, float, np.number)):
            return Quaternion(self.q * float(other))
        return NotImplemented

    def __rmul__(self, other: Any) -> Quaternion:
        if isinstance(other, (int, float, np.number)):
            return Quaternion(float(other) * self.q)
        return NotImplemented

    def __add__(self, other: Any) -> Quaternion:
        if isinstance(other, Quaternion):
            return Quaternion(self.q + other.q)
        return NotImplemented

    def __sub__(self, other: Any) -> Quaternion:
        if isinstance(other, Quaternion):
            return Quaternion(self.q - other.q)
        return NotImplemented

    def __neg__(self) -> Quaternion:
        return Quaternion(-self.q)

    def __truediv__(self, other: Any) -> Quaternion:
        if isinstance(other, (int, float, np.number)):
            return Quaternion(self.q / float(other))
        if isinstance(other, Quaternion):
            return self * other.inverse
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Quaternion):
            return bool(np.allclose(self.q, other.q, atol=1e-13, rtol=1e-13))
        return False

    def __getitem__(self, index: Any) -> Any:
        return self.q[index]

    def __iter__(self) -> Iterator[float]:
        return iter(self.q)

    def __len__(self) -> int:
        return 4

    def __copy__(self) -> Quaternion:
        return Quaternion(self.q.copy())

    def __repr__(self) -> str:
        return f"Quaternion({self.q[0]!r}, {self.q[1]!r}, {self.q[2]!r}, {self.q[3]!r})"

    def __str__(self) -> str:
        return f"{self.q[0]:+.3f} {self.q[1]:+.3f}i {self.q[2]:+.3f}j {self.q[3]:+.3f}k"
