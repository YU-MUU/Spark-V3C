"""感知层：把一帧像素变成向量场单元。

    一帧 → 逐像素梯度（向量场）→ 平分成 N 个单元 → 每单元重采样成定长编码

平分的意义：
    单元位置 = i / N，相对位置与输入分辨率无关
    单元编码 = 4×3 个小格，每格 1 字节方向码 → 12 字节
    所以 160×120 和 1280×720 的同一个单元，字节长度一样，才可比

方向码：0 = 无梯度，1..bins = 方向档
"""

from __future__ import annotations

import math

SUB_W, SUB_H = 4, 3          # 每个单元重采样成 4×3 个小格
UNIT_BYTES = SUB_W * SUB_H   # 12 字节


def _gradients(pixels: bytes, w: int, h: int, stride: int = 1):
    """返回采样点的 (x, y, gx, gy)，用中心差分。"""
    out = []
    for y in range(1, h - 1, stride):
        row = y * w
        for x in range(1, w - 1, stride):
            i = row + x
            gx = pixels[i + 1] - pixels[i - 1]
            gy = pixels[i + w] - pixels[i - w]
            out.append((x, y, gx, gy))
    return out


def _code(gx: int, gy: int, bins: int = 4) -> int:
    """方向码：0=无梯度，1..4=方向档。

    用"主轴 + 符号"判方向，不用 atan2——汇编侧用同一套，两边结果必须一致。
        1  x 负    2  y 正    3  x 正    4  y 负
    """
    if abs(gx) + abs(gy) <= 4:              # 平坦处：无梯度
        return 0
    if abs(gy) > abs(gx):
        return 2 if gy > 0 else 4
    return 3 if gx > 0 else 1


def encode_frame(pixels: bytes, w: int, h: int, cells: int = 16,
                 bins: int = 4) -> list[bytes]:
    """把一帧编码成 cells 个定长单元。单元数必须是平方数。"""
    side = int(round(math.sqrt(cells)))
    if side * side != cells:
        raise ValueError("cells 必须是平方数")
    stride = max(1, min(w, h) // 48)        # 控制计算量，不改变输出长度
    pts = [(x, y, _code(gx, gy, bins))
           for x, y, gx, gy in _gradients(pixels, w, h, stride)]

    units = []
    for cy in range(side):
        for cx in range(side):
            x0, x1 = cx * w // side, (cx + 1) * w // side
            y0, y1 = cy * h // side, (cy + 1) * h // side
            sub = [[[] for _ in range(SUB_W)] for _ in range(SUB_H)]
            for x, y, c in pts:
                if x0 <= x < x1 and y0 <= y < y1:
                    sx = min(SUB_W - 1, (x - x0) * SUB_W // max(x1 - x0, 1))
                    sy = min(SUB_H - 1, (y - y0) * SUB_H // max(y1 - y0, 1))
                    sub[sy][sx].append(c)
            code = bytearray(UNIT_BYTES)
            for sy in range(SUB_H):
                for sx in range(SUB_W):
                    vals = sub[sy][sx]
                    if vals:
                        # 众数：该小格里最主要的方向
                        code[sy * SUB_W + sx] = max(set(vals), key=vals.count)
            units.append(bytes(code))
    return units


def cell_name(zone: str, t: int, k: int) -> str:
    return f"{zone}_{t}_cell{k}"


def pixel_name(zone: str, t: int) -> str:
    return f"{zone}_{t}_px"


def whole_name(zone: str, t: int) -> str:
    return f"{zone}_{t}"


# ---------------------------------------------------------------- 声音单元
def audio_units(pcm: bytes, units: int = 4, slices: int = 12) -> list[bytes]:
    """把一段 PCM 切成 units 个单元，每个单元 slices 字节。

    每个字节是该时间片内样本绝对值的均值，量化到 0..255。
    这是包络，不是频谱——它只描述"这一段有多响"，和画面单元一样定长。
    """
    import array

    a = array.array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    if not a:
        return [bytes(slices)] * units

    per = max(1, len(a) // units)
    out: list[bytes] = []
    for u in range(units):
        block = a[u * per:(u + 1) * per]
        if not block:
            out.append(bytes(slices))
            continue
        step = max(1, len(block) // slices)
        codes = bytearray()
        for k in range(slices):
            seg = block[k * step:(k + 1) * step]
            if not seg:
                codes.append(0)
                continue
            mean = sum(abs(x) for x in seg) // len(seg)
            codes.append(min(255, mean // 128))
        out.append(bytes(codes))
    return out


# ---------------------------------------------------------------- 粒度阶梯
# "大概"不是阈值，是换一档粒度再比一次。
LEVELS = (16, 4, 1)


def encode_levels(pixels: bytes, w: int, h: int, bins: int = 4,
                  levels=LEVELS) -> dict[int, list[bytes]]:
    """同一帧在多个粒度上各编一套单元。

    16 个单元 = 细层，4 = 中层，1 = 粗层。三层都是定长字节。
    """
    return {n: encode_frame(pixels, w, h, n, bins) for n in levels}


# ---------------------------------------------------------------- 大致吻合
def approx_same(a: bytes, b: bytes, tol: int = 1) -> bool:
    """两个单元"大致一样"：不同的字节数不超过 tol。

    只用于模块拼接与预测，不参与判定。判定仍然是完全相等。
    """
    if len(a) != len(b):
        return False
    diff = 0
    for x, y in zip(a, b):
        if x != y:
            diff += 1
            if diff > tol:
                return False
    return True
