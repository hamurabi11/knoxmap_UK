"""KnoxMap UK: a map's land warped, so each settlement can lie square to the tiles at its own turn
(Building_types/src/checks/settlement_frames.py makes it; LOG 2026-11-01 #C6).

A triangle mesh every `spacing` metres over the real ground (UTM, the projector's zone, from
`origin`), each point's place in the warped frame (metres). Between points the warp is linear
in each triangle (every square cut corner to corner, lower-left to upper-right); outside the
mesh the edge triangle's carries on. Kept in the map's info.json as a dict ("warp"), so every
step that builds the map's Projector from info.json gets it.
"""
from __future__ import annotations

import numpy as np

NEWTON_STEPS = 8
NEWTON_TOL_M = 1e-4


class Warp:
    def __init__(self, d: dict):
        self.epsg = int(d["epsg"])
        self.x0, self.y0 = (float(v) for v in d["origin"])
        self.h = float(d["spacing"])
        self.nx, self.ny = int(d["nx"]), int(d["ny"])
        self.q = np.asarray(d["warped"], float).reshape(self.ny * self.nx, 2)
        gx, gy = np.meshgrid(np.arange(self.nx) * self.h, np.arange(self.ny) * self.h)
        self.p = np.stack([gx.ravel(), gy.ravel()], axis=1)
        # the best single turn and shift: the first guess for the inverse
        self._back = np.linalg.lstsq(np.c_[self.q, np.ones(len(self.q))], self.p, rcond=None)[0]

    def _cell(self, rx, ry):
        cx = np.clip(np.floor(rx / self.h).astype(int), 0, self.nx - 2)
        cy = np.clip(np.floor(ry / self.h).astype(int), 0, self.ny - 2)
        a = cy * self.nx + cx
        u = (rx - cx * self.h) / self.h
        v = (ry - cy * self.h) / self.h
        return a, u, v

    def _affine(self, a, u, v):
        """The triangle's map: q(a) + u * du + v * dv (du, dv per unit of u, v)."""
        q = self.q
        b, c, d = a + 1, a + self.nx, a + self.nx + 1
        upper = u >= v                                   # triangle a b d, else a d c
        du = np.where(upper[:, None], q[b] - q[a], q[d] - q[c])
        dv = np.where(upper[:, None], q[d] - q[b], q[c] - q[a])
        return q[a], du, dv

    def forward(self, x, y):
        """Real (UTM metres) to warped metres; scalars or arrays."""
        scalar = np.ndim(x) == 0
        rx = np.atleast_1d(np.asarray(x, float)) - self.x0
        ry = np.atleast_1d(np.asarray(y, float)) - self.y0
        a, u, v = self._cell(rx, ry)
        q0, du, dv = self._affine(a, u, v)
        out = q0 + u[:, None] * du + v[:, None] * dv
        # a single point as plain floats, as pyproj gives them (numpy's bools from comparing
        # numpy floats do not go into JSON: a map's places.json)
        return (float(out[0, 0]), float(out[0, 1])) if scalar else (out[:, 0], out[:, 1])

    def inverse(self, wx, wy):
        """Warped metres back to real (UTM metres): Newton on the forward map, each step
        exact within a triangle."""
        scalar = np.ndim(wx) == 0
        w = np.stack([np.atleast_1d(np.asarray(wx, float)), np.atleast_1d(np.asarray(wy, float))], 1)
        r = np.c_[w, np.ones(len(w))] @ self._back
        for _ in range(NEWTON_STEPS):
            a, u, v = self._cell(r[:, 0], r[:, 1])
            q0, du, dv = self._affine(a, u, v)
            err = w - (q0 + u[:, None] * du + v[:, None] * dv)
            if np.abs(err).max(initial=0.0) < NEWTON_TOL_M:
                break
            J = np.stack([du, dv], 2) / self.h               # d(warped)/d(real), per point
            r = r + np.linalg.solve(J, err[..., None])[..., 0]
        x, y = r[:, 0] + self.x0, r[:, 1] + self.y0
        return (float(x[0]), float(y[0])) if scalar else (x, y)
