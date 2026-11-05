"""Shared geometry helpers."""

import numpy as np

C = np.array([1228.0, 921.0])


def affine_h(cfg):
    S = cfg["scale"]
    N = np.array([[1 / S, 0, -C[0] / S], [0, 1 / S, -C[1] / S], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [cfg["l"][0], cfg["l"][1], 1]])
    c, s = np.cos(cfg["phi"]), np.sin(cfg["phi"])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return R @ P @ N


def rot_to_z(n):
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), n @ z
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def metric_h(cfg, f, pp=None):
    """Plane rectification for focal f and principal point pp (image centre by default)."""
    pp = C if pp is None else np.asarray(pp, float)
    S = cfg["scale"]
    lc = np.array([cfg["l"][0] / S, cfg["l"][1] / S, 1.0])  # vanishing line, px about C
    lc = np.array([lc[0], lc[1], lc[2] + lc[:2] @ (pp - C)])  # same line, px about pp
    K = np.diag([f, f, 1.0])
    n = K.T @ lc
    if n[2] < 0:
        n = -n
    R = rot_to_z(n)
    Tc = np.array([[1, 0, -pp[0]], [0, 1, -pp[1]], [0, 0, 1]])
    return K @ R @ np.linalg.inv(K) @ Tc


def affine_between(cfg, f, pp=None):
    M = metric_h(cfg, f, pp) @ np.linalg.inv(affine_h(cfg))
    M = M / M[2, 2]
    return M[:2, :2], np.abs(M[2, :2]).max()
