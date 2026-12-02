"""想象引擎的最小版：用（形状 W，运动状态 M）预测下一帧的 W。

世界是 sim3d 的仿真房间。没有物理公式，只有"上次这样之后出现了那样"。
"""
from __future__ import annotations

import math
from collections import defaultdict

from Body.v3b import Ard, Judgment, _hash
from sim3d import Body, World, render_frame

FPS = 5.0
N = 100
REBUILD = 5          # 每 5 帧重build一次 C/W


def phase(t: float) -> str:
    if t < 6:
        return "still"
    if t < 12:
        return "turn-right"
    if t < 16:
        return "still"
    return "turn-left"


def m_class(body: Body) -> str:
    """运动状态的粗分类：转向速率取整到 10°/s。"""
    k = int(round(body.yaw_rate * 180 / math.pi / 10.0))
    return f"M{k}"


def cell_class(j: Judgment, t: int, k: int) -> str:
    rid = j.ard.by_name.get(f"F_{t}_cell{k}")
    if rid is None:
        return "-"
    w = j.w_of(rid)
    if w:
        return w[0]
    return "u" + _hash(j.ard.raw(rid).payload)[:8]


def main() -> None:
    world, body = World(), Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    stats = defaultdict(lambda: [0, 0])
    prev = None
    covered = total = 0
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
        m = j.ard.add("M", i, body.motion_bytes(), name=f"M_{i}_state")
        j.ard.add_index("A", f"m{i}", (m,), i)

        if i % REBUILD == 0:
            for r in j.ard.by_zone["F"]:
                if "_cell" in (j.ard.raw(r).name or "") and j.ard.indexed_by(r):
                    j.form_c(r, "A")
            j.form_wholes()

        classes = [cell_class(j, i, k) for k in range(16)]
        if prev is not None:
            m_prev, classes_prev = prev
            hits = preds = 0
            for k in range(16):
                cand = j.predict(classes_prev[k], m_prev)
                if not cand:
                    continue
                preds += 1
                hits += classes[k] in cand
            ph = phase(t)
            stats[ph][0] += hits
            stats[ph][1] += preds
            covered += preds
            total += 16
            # 先预测，后记录：这一对只影响以后
            for k in range(16):
                j.record_transition(classes_prev[k], m_prev, classes[k], i)
        prev = (m_class(body), classes)

    print(f"帧 {N}  有转移可查 {covered}/{total} ({covered/total*100:.0f}%)")
    for ph, (h, p) in stats.items():
        print(f"  {ph:<10} 命中 {h:>4} / {p:>4}  "
              f"{h/p*100 if p else 0:>5.1f}%")
    th = sum(v[0] for v in stats.values())
    tp = sum(v[1] for v in stats.values())
    print(f"总命中率 {th/tp*100 if tp else 0:.1f}%  "
          f"转移记录 {len(j.record.of('transition'))}")


if __name__ == "__main__":
    main()
