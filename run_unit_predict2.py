"""单元级预测：分辨率 × 噪声。

对比 cells=16 / 64，噪声 0 / ±2 / ±4。
指标分开报：
    set 命中    并列全取（键下所有出现过的下一字节）
    sole 命中   只统计键下只有一个答案的情况（不含并列模糊）
    恒等基线    下一字节 = 当前字节
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS, N = 5.0, 120


def m_bucket(body: Body) -> int:
    return int(round(body.yaw_rate * 180 / math.pi / 10.0))


def run(cells: int, noise: int) -> dict:
    world, body = World(), Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    rnd = random.Random(3)
    table: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    prev = None
    hit = tot = sole_hit = sole_tot = base_hit = changed = changed_hit = 0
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
        frame = render_frame(world, body.yaw, body.pitch)
        if noise:
            frame = bytes(max(0, min(255, v + rnd.randint(-noise, noise)))
                          for v in frame)
        j.judge_frame("F", i, frame, 16, 12, angle=round(math.degrees(body.yaw) % 360, 1))
        units = encode_frame(frame, 16, 12, cells)
        mb = m_bucket(body)
        if prev is not None:
            m_prev, pu = prev
            for k, cur in enumerate(pu):
                nxt = units[k]
                for jx in range(12):
                    cand = table.get((jx, cur[jx], m_prev))
                    ok = bool(cand) and nxt[jx] in cand
                    hit += ok
                    tot += 1
                    if cand and len(cand) == 1:
                        sole_tot += 1
                        sole_hit += ok
                    base_hit += cur[jx] == nxt[jx]
                    if cur[jx] != nxt[jx]:
                        changed += 1
                        changed_hit += ok
            for k, cur in enumerate(pu):
                for jx in range(12):
                    table[(jx, cur[jx], m_prev)].add(units[k][jx])
        prev = (mb, units)
    return {
        "cells": cells, "noise": noise,
        "set": hit / tot * 100, "sole": sole_hit / sole_tot * 100 if sole_tot else 0.0,
        "sole_n": sole_tot / tot * 100, "base": base_hit / tot * 100,
        "changed": changed / tot * 100,
        "changed_hit": changed_hit / changed * 100 if changed else 0.0,
    }


def main() -> None:
    print("层  噪声  set命中  sole命中(占比%)  恒等  变化字节占比  变化字节上")
    for cells in (16, 64):
        for noise in (0, 2, 4):
            r = run(cells, noise)
            print(f"{r['cells']:>2}  ±{r['noise']}   {r['set']:>5.1f}%  "
                  f"{r['sole']:>5.1f}% ({r['sole_n']:>4.1f}%)   "
                  f"{r['base']:>5.1f}%   {r['changed']:>5.1f}%   "
                  f"{r['changed_hit']:>6.1f}%")


if __name__ == "__main__":
    main()
