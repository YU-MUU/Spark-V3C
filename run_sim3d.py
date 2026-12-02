"""在三维仿真世界里跑一段：相机 → F 区，朝向 → D 区，运动状态 → M 区。"""
from __future__ import annotations

import math

from Body.v3b import Ard, Judgment
from sim3d import Body, World, render_frame

FPS = 5.0
SECONDS = 24.0


def control(t: float) -> tuple[float, float]:
    """转向指令：右转 90°/s — 停 — 左转 60°/s — 停。"""
    if t < 4:
        return math.radians(90), 0.0
    if t < 8:
        return 0.0, 0.0
    if t < 12:
        return math.radians(-60), 0.0
    if t < 16:
        return 0.0, 0.3
    return math.radians(45), 0.15


def main() -> None:
    world = World()
    body = Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    n = int(SECONDS * FPS)
    m = g = 0
    for i in range(n):
        t = i * dt
        yaw_cmd, speed_cmd = control(t)
        body.step(dt, yaw_cmd, speed_cmd)
        frame = render_frame(world, body.yaw, body.pitch)
        deg = math.degrees(body.yaw) % 360.0
        res = j.judge_frame("F", i, frame, 16, 12, angle=round(deg, 1))
        j.ard.add("M", i, body.motion_bytes(), name=f"M_{i}_state")
        m += sum(1 for r in res if r[0] == "A")
        g += sum(1 for r in res if r[0] == "gap")

    per_unit = {}
    for r in j.ard.by_zone["F"]:
        ang = j.angles_of(r)
        if ang and "_cell" in (j.ard.raw(r).name or ""):
            per_unit[r] = ang
    multi = sum(1 for v in per_unit.values() if len(v) >= 2)
    groups = set()
    for r in per_unit:
        cid = j.form_c(r, "A")
        if cid:
            groups.add(cid)

    print(f"时长 {SECONDS:.0f}s  帧 {n}  单元 {n*16}")
    print(f"匹配 {m}  缺口 {g}  匹配率 {m/(m+g)*100:.1f}%")
    print(f"不同模式 {len(per_unit)}  多角度单元 {multi}"
          f"  ({multi/len(per_unit)*100:.0f}%)")
    if per_unit:
        mx = max(per_unit.values(), key=len)
        print(f"最多角度 {len(mx)} 个，范围 {min(mx):.0f}°–{max(mx):.0f}°")
    print(f"C 组 {len(groups)}")
    print(f"M 区记录 {len(j.ard.by_zone['M'])}  D 区 {len(j.ard.by_zone['D'])}"
          f"  R 记录 {len(j.record.of('frame'))}")


if __name__ == "__main__":
    main()
