"""候选集合预测：每个字节给一个集合，观测落在集合里就算吻合。

三个数：
    覆盖      有集合可查的字节比例
    集合大小  平均几个候选
    命中      观测落在集合里的比例
对照：单值预测（取集合里出现最多的那个）。
"""
from __future__ import annotations

import math
from collections import Counter

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS, N = 5.0, 120


def m_bucket(body: Body) -> int:
    return int(round(body.yaw_rate * 180 / math.pi / 10.0))


def main() -> None:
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

    hit = cov = tot = 0
    size = 0
    exact = exact_tot = 0
    base_hit = 0
    for i in range(N):
        if i == 0:
            continue
        mb = buckets[i - 1]
        for k in range(16):
            cur, nxt = units[i - 1][k], units[i][k]
            up = units[i - 1][k - 4][0] if k >= 4 else 0
            down = units[i - 1][k + 4][0] if k < 12 else 0
            pred = j.predict_sets(cur, mb, up, down)
            for jx in range(12):
                tot += 1
                base_hit += cur[jx] == nxt[jx]
                s = pred[jx]
                if not s:
                    continue
                cov += 1
                size += len(s)
                hit += nxt[jx] in s
                exact_tot += 1
                exact += (min(s) if len(s) == 1 else -1) == nxt[jx]
        for k in range(16):
            cur, nxt = units[i - 1][k], units[i][k]
            up = units[i - 1][k - 4][0] if k >= 4 else 0
            down = units[i - 1][k + 4][0] if k < 12 else 0
            for jx in range(12):
                ctx = j.key_of(cur, jx, mb, up, down)
                j.record_edge(ctx, nxt[jx], i)

    print(f"覆盖 {cov/tot*100:5.1f}%   平均集合大小 {size/cov:.2f}   "
          f"命中 {hit/cov*100:5.1f}%")
    print(f"单值预测（集合为单元素时）：{exact/exact_tot*100:5.1f}% "
          f"({exact_tot} 个字节)")
    print(f"恒等基线 {base_hit/tot*100:5.1f}%")


if __name__ == "__main__":
    main()
