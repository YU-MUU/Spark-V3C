"""变换式模块：组合深度 vs 准确率。

一条变换 = 一组 (位置, 当前字节, 运动桶) → 下一字节。
组合 h 步 = 把变换连续作用 h 次。
对照：恒等（什么都不做，直接拿 h 步前的单元当预测）。
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS, N = 5.0, 120
HORIZONS = (1, 2, 3)


def m_bucket(body: Body) -> int:
    return int(round(body.yaw_rate * 180 / math.pi / 10.0))


def apply(table, unit: bytes, mb: int) -> tuple[bytes, bool]:
    """把变换作用一次。返回 (预测单元, 是否每个字节都有规则)。"""
    out = bytearray(unit)
    complete = True
    for jx in range(12):
        cand = table.get((jx, unit[jx], mb))
        if not cand:
            complete = False
            continue
        # 出现次数最多的那个（并列时取编号最小的，保证确定性）
        best = max(cand.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        out[jx] = best
    return bytes(out), complete


def main() -> None:
    world, body = World(), Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    table: dict[tuple[int, int, int], Counter] = defaultdict(Counter)
    units: list[list[bytes]] = []
    buckets: list[int] = []
    for i in range(N):
        t = i * dt
        if t < 6:
            cmd = (0.0, 0.0)
        elif t < 12:
            cmd = (math.radians(40), 0.0)
        elif t < 16:
            cmd = (0.0, 0.0)
        else:
            cmd = (math.radians(-40), 0.0)
        body.step(dt, *cmd)
        j.judge_frame("F", i, render_frame(world, body.yaw, body.pitch),
                      16, 12, angle=round(math.degrees(body.yaw) % 360, 1))
        px = j.ard.raw(j.ard.by_name[f"F_{i}_px"]).payload
        units.append(encode_frame(px, 16, 12))
        buckets.append(m_bucket(body))

    stats = {h: {"bytes": [0, 0], "full": [0, 0], "cov": [0, 0],
                 "fire": [0, 0]} for h in HORIZONS}
    base = {h: {"bytes": [0, 0], "full": [0, 0]} for h in HORIZONS}

    for i in range(N):
        for h in HORIZONS:
            if i - h < 0:
                continue
            mb = buckets[i - h]
            pred_units, complete, ok_units = [], True, 0
            for k in range(16):
                cur = units[i - h][k]
                p = cur
                for _ in range(h):
                    p, c = apply(table, p, mb)
                    complete = complete and c
                pred_units.append(p)
                if p == units[i][k]:
                    ok_units += 1
            changed = sum(a != b for pu, tu in zip(pred_units, units[i - h])
                          for a, b in zip(pu, tu))
            stats[h]["fire"][0] += changed
            stats[h]["fire"][1] += 192
            if complete:
                bc = sum(a == b for pu, tu in zip(pred_units, units[i])
                         for a, b in zip(pu, tu))
                stats[h]["bytes"][0] += bc
                stats[h]["bytes"][1] += 192
                stats[h]["full"][0] += ok_units
                stats[h]["full"][1] += 16
                stats[h]["cov"][0] += 1
                stats[h]["cov"][1] += 1
            else:
                stats[h]["cov"][1] += 1
            # 恒等基线
            bc = sum(a == b for pu, tu in zip(units[i - h], units[i])
                     for a, b in zip(pu, tu))
            base[h]["bytes"][0] += bc
            base[h]["bytes"][1] += 192
            base[h]["full"][0] += sum(1 for k in range(16)
                                      if units[i - h][k] == units[i][k])
            base[h]["full"][1] += 16
        # 记录转移（因果：只影响以后）
        if i >= 1:
            for k in range(16):
                for jx in range(12):
                    table[(jx, units[i - 1][k][jx], buckets[i - 1])][
                        units[i][k][jx]] += 1

    print("步  覆盖   字节准确率  整单元全对   恒等(字节/整单元)   模型改动")
    for h in HORIZONS:
        s, b = stats[h], base[h]
        cov = s["cov"][0] / s["cov"][1] * 100
        ba = s["bytes"][0] / s["bytes"][1] * 100 if s["bytes"][1] else 0
        fu = s["full"][0] / s["full"][1] * 100 if s["full"][1] else 0
        bb = b["bytes"][0] / b["bytes"][1] * 100
        bf = b["full"][0] / b["full"][1] * 100
        fire = s["fire"][0] / s["fire"][1] * 100
        print(f"{h}   {cov:>5.1f}%   {ba:>9.1f}%  {fu:>10.1f}%   "
              f"{bb:>5.1f}% / {bf:>5.1f}%   改动率 {fire:>4.1f}%")


if __name__ == "__main__":
    main()
