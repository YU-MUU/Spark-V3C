"""三维物理仿真世界：纯软件渲染 + 简单刚体。

给 V3B 提供三样东西：
    F 区     相机看到的灰度帧
    D 区     相机朝向（角度）
    M 区     自身运动状态（转向速率、前进速度）

没有第三方依赖之外的东西：只用 numpy 做向量运算，PIL 只用于导出预览。
"""
from __future__ import annotations

import math

import numpy as np

W, H = 16, 12
ROOM = 6.0          # 房间半边长
EYE = 1.2           # 相机高度
FOV = 0.9           # 视场（弧度，半角）

LIGHT = np.array([0.4, 0.85, 0.35])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


class World:
    """一个房间 + 几个球。检查板地面负责提供纹理。"""

    def __init__(self) -> None:
        self.spheres = [
            (np.array([2.4, 0.9, 2.1]), 0.9, 0.85),
            (np.array([-2.8, 0.7, 1.0]), 0.7, 0.55),
            (np.array([0.6, 1.1, -3.2]), 1.1, 0.70),
            (np.array([-1.4, 0.5, -1.9]), 0.5, 0.95),
        ]

    # -- 求交 ---------------------------------------------------------
    def hit(self, o: np.ndarray, d: np.ndarray) -> tuple[float, float]:
        best_t = 1e9
        shade = 0.0
        # 地面 y = 0
        if d[1] < -1e-6:
            t = -o[1] / d[1]
            if 0 < t < best_t:
                p = o + d * t
                if abs(p[0]) <= ROOM and abs(p[2]) <= ROOM:
                    check = (int(math.floor(p[0])) + int(math.floor(p[2]))) % 2
                    best_t, shade = t, 0.75 if check else 0.35
        # 四面墙
        for axis, sign in ((0, 1), (0, -1), (2, 1), (2, -1)):
            if abs(d[axis]) < 1e-6:
                continue
            t = (sign * ROOM - o[axis]) / d[axis]
            if not (0 < t < best_t):
                continue
            p = o + d * t
            if axis == 0 and abs(p[2]) <= ROOM and 0 <= p[1] <= 3:
                best_t, shade = t, 0.45
            elif axis == 2 and abs(p[0]) <= ROOM and 0 <= p[1] <= 3:
                best_t, shade = t, 0.55
        # 天花板 y = 3
        if d[1] > 1e-6:
            t = (3.0 - o[1]) / d[1]
            if 0 < t < best_t:
                p = o + d * t
                if abs(p[0]) <= ROOM and abs(p[2]) <= ROOM:
                    best_t, shade = t, 0.30
        # 球
        for c, r, albedo in self.spheres:
            oc = o - c
            b = float(np.dot(oc, d))
            cc = float(np.dot(oc, oc)) - r * r
            disc = b * b - cc
            if disc <= 0:
                continue
            t = -b - math.sqrt(disc)
            if 0 < t < best_t:
                p = o + d * t
                n = (p - c) / r
                lam = max(0.0, float(np.dot(n, LIGHT)))
                best_t, shade = t, albedo * (0.55 + 0.75 * lam)
        return best_t, shade


def render(world: World, yaw: float, pitch: float = 0.0,
           w: int = W, h: int = H) -> bytes:
    o = np.array([0.0, EYE, 0.0])
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    out = bytearray(w * h)
    for j in range(h):
        vy = (0.5 - (j + 0.5) / h) * 2 * FOV + pitch
        for i in range(w):
            vx = ((i + 0.5) / w * 2 - 1) * FOV * (w / h)
            d = fwd + right * vx + up * vy
            d = d / np.linalg.norm(d)
            t, shade = world.hit(o, d)
            if t >= 1e8:
                v = 0
            else:
                fog = 1.0 / (1.0 + t * 0.12)
                v = int(max(0, min(255, 255 * shade * fog)))
            out[j * w + i] = v
    return bytes(out)


class Body:
    """只有转向和前进两个自由度，够测方向感知。"""

    def __init__(self) -> None:
        self.yaw = 0.0
        self.pitch = 0.0
        self.yaw_rate = 0.0
        self.speed = 0.0

    def step(self, dt: float, yaw_cmd: float, speed_cmd: float) -> None:
        # 一阶惯性：指令不立刻变成速率
        self.yaw_rate += (yaw_cmd - self.yaw_rate) * min(1.0, dt * 4.0)
        self.speed += (speed_cmd - self.speed) * min(1.0, dt * 4.0)
        self.yaw += self.yaw_rate * dt
        self.pitch = 0.12 * math.sin(self.yaw * 0.7)

    def motion_bytes(self) -> bytes:
        """M 区要存的东西：当前运动状态。"""
        return (int(round(self.yaw_rate * 100)).to_bytes(2, "little", signed=True)
                + int(round(self.pitch * 100)).to_bytes(2, "little", signed=True)
                + int(round(self.speed * 100)).to_bytes(2, "little", signed=True))


def render_frame(world: World, yaw: float, pitch: float = 0.0,
                 scale: int = 4) -> bytes:
    """4 倍超采样再降采样：16×12 的判定帧，边缘更稳。"""
    big = render(world, yaw, pitch, W * scale, H * scale)
    out = bytearray(W * H)
    n = scale * scale
    for j in range(H):
        for i in range(W):
            acc = 0
            for dy in range(scale):
                base = (j * scale + dy) * W * scale
                for dx in range(scale):
                    acc += big[base + i * scale + dx]
            out[j * W + i] = acc // n
    return bytes(out)
