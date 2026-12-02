"""一 → 二 → 三：加宽上下文、重测组合深度、把模块显式化。"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS, N = 5.0, 120
GRID = 4


def m_bucket(body: Body) -> int:
    return int(round(body.yaw_rate * 180 / math.pi / 10.0))


def nb(units, k, jx, dy, dx=0):
    y, x = divmod(k, GRID)
    ny, nx = y + dy, x + dx
    if not (0 <= ny < GRID and 0 <= nx < GRID):
        return 0
    return units[ny * GRID + nx][jx]


def key(units, k, jx, mb, ctx):
    u = units[k]
    b = u[jx]
    left = u[max(0, jx - 1)]
    right = u[min(11, jx + 1)]
    if ctx == 2:
        return (jx, b, left, right, mb)
    if ctx == 3:
        return (jx, b, left, right, nb(units, k, jx, -1), mb)
    return (jx, b, left, right, nb(units, k, jx, -1),
            nb(units, k, jx, +1), mb)


def collect():
    world, body = World(), Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    units, buckets = [], []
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
    return units, buckets


def step_one(units, buckets):
    print("== 一：上下文加宽（1 步）")
    for ctx in (2, 3, 4):
        table = defaultdict(Counter)
        hit = cov = tot = 0
        base_hit = base_tot = 0
        for i in range(N):
            if i >= 1:
                mb = buckets[i - 1]
                for k in range(16):
                    cur, nxt = units[i - 1][k], units[i][k]
                    for jx in range(12):
                        base_tot += 1
                        base_hit += cur[jx] == nxt[jx]
                        tot += 1
                        cand = table.get(key(units[i - 1], k, jx, mb, ctx))
                        if cand:
                            cov += 1
                            hit += cand.most_common(1)[0][0] == nxt[jx]
                for k in range(16):
                    cur, nxt = units[i - 1][k], units[i][k]
                    for jx in range(12):
                        table[key(units[i - 1], k, jx, mb, ctx)][nxt[jx]] += 1
        print(f"  ctx{ctx}  覆盖 {cov/tot*100:5.1f}%  "
              f"覆盖内准确 {hit/cov*100 if cov else 0:5.1f}%  "
              f"恒等 {base_hit/base_tot*100:5.1f}%")


def step_two(units, buckets, ctx):
    print(f"== 二：组合深度（ctx{ctx}）")
    table = defaultdict(Counter)
    for h in (1, 2, 3):
        table = defaultdict(Counter)
        hit = cov = tot = 0
        base_hit = base_tot = 0
        for i in range(N):
            if i >= h:
                mb = buckets[i - h]
                for k in range(16):
                    cur, nxt = units[i - h][k], units[i][k]
                    pred = bytearray(cur)
                    complete = True
                    for _ in range(h):
                        for jx in range(12):
                            cand = table.get(key([bytes(pred)] * 16, 0, jx, mb, ctx)) \
                                if False else table.get(
                                    (jx, pred[jx], pred[max(0, jx - 1)],
                                     pred[min(11, jx + 1)] if ctx == 2 else
                                     pred[min(11, jx + 1)], mb))
                            if not cand:
                                complete = False
                                continue
                            pred[jx] = cand.most_common(1)[0][0]
                    for jx in range(12):
                        base_tot += 1
                        base_hit += cur[jx] == nxt[jx]
                        tot += 1
                        if complete:
                            cov += 1
                            hit += pred[jx] == nxt[jx]
            if i >= 1:
                for k in range(16):
                    for jx in range(12):
                        table[(jx, units[i - 1][k][jx],
                               units[i - 1][k][max(0, jx - 1)],
                               units[i - 1][k][min(11, jx + 1)],
                               buckets[i - 1])][units[i][k][jx]] += 1
        print(f"  {h} 步  覆盖 {cov/tot*100:5.1f}%  "
              f"覆盖内准确 {hit/cov*100 if cov else 0:5.1f}%  "
              f"恒等 {base_hit/base_tot*100:5.1f}%")


def step_three(units, buckets):
    print("== 三：把模块显式化（左邻, 自身, 右邻）")
    mod_next = defaultdict(Counter)
    mod_count = Counter()
    for i in range(1, N):
        mb = buckets[i - 1]
        for k in range(16):
            cur, nxt = units[i - 1][k], units[i][k]
            for jx in range(12):
                m = (cur[max(0, jx - 1)], cur[jx], cur[min(11, jx + 1)])
                mod_count[m] += 1
                mod_next[(m, mb)][nxt[jx]] += 1
    total = sum(mod_count.values())
    single = sum(1 for m, c in mod_count.items() if c == 1)
    multi = sum(1 for m, c in mod_count.items() if c >= 2)
    top = mod_count.most_common(3)
    # 稳定度：同模块同桶下，最常见的下一字节占比
    stable = sum(1 for c in mod_next.values()
                 if c.most_common(1)[0][1] == sum(c.values()))
    print(f"  模块实例 {total}  不同模块 {len(mod_count)}  "
          f"只出现一次 {single}  出现≥2 {multi}")
    print(f"  最常见模块 {top}")
    print(f"  同模块同桶下答案唯一的比例 "
          f"{stable/len(mod_next)*100:.1f}%（{len(mod_next)} 个键）")


if __name__ == "__main__":
    units, buckets = collect()
    step_one(units, buckets)
    step_two(units, buckets, 3)
    step_three(units, buckets)
