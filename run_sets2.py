"""集合大小的分布：静止 vs 转向，分位数与直方图。"""
from __future__ import annotations

import math

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS, N = 5.0, 120


def m_bucket(body: Body) -> int:
    return int(round(body.yaw_rate * 180 / math.pi / 10.0))


def pct(xs, q):
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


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

    sizes = {"still": [], "turn": []}
    hits = {"still": [0, 0], "turn": [0, 0]}
    cov = {"still": [0, 0], "turn": [0, 0]}
    hist = {"still": [0] * 5, "turn": [0] * 5}
    for i in range(1, N):
        ph = "still" if abs(buckets[i - 1]) == 0 else "turn"
        mb = buckets[i - 1]
        for k in range(16):
            cur, nxt = units[i - 1][k], units[i][k]
            up = units[i - 1][k - 4][0] if k >= 4 else 0
            down = units[i - 1][k + 4][0] if k < 12 else 0
            pred = j.predict_sets(cur, mb, up, down)
            for jx in range(12):
                s = pred[jx]
                cov[ph][1] += 1
                if not s:
                    continue
                cov[ph][0] += 1
                sizes[ph].append(len(s))
                hits[ph][1] += 1
                hits[ph][0] += nxt[jx] in s
                hist[ph][min(4, len(s))] += 1
            for jx in range(12):
                j.record_edge(j.key_of(cur, jx, mb, up, down), nxt[jx], i)

    for ph in ("still", "turn"):
        ss = sizes[ph]
        print(f"{ph}: 覆盖 {cov[ph][0]/cov[ph][1]*100:5.1f}%  "
              f"集合 均值 {sum(ss)/len(ss) if ss else 0:.2f}  "
              f"中位 {pct(ss,.5)}  p90 {pct(ss,.9)}  p99 {pct(ss,.99)}  "
              f"最大 {max(ss) if ss else 0}  "
              f"命中 {hits[ph][0]/hits[ph][1]*100:5.1f}%")
        h = hist[ph]
        tot = sum(h)
        print("      集合大小 1/2/3/4+: " +
              " / ".join(f"{x/tot*100:.0f}%" for x in h))


if __name__ == "__main__":
    main()
