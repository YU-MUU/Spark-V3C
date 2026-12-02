"""自制素材：旋转全景扫描 + 角度落点。

纹理分四段，各段统计不同（平滑 / 细密 / 噪声 / 条纹），
两圈扫描，可加噪声。确定性，不依赖外部数据。
"""
from __future__ import annotations

import math
import random
from collections import Counter

from Body.v3b import Ard, Judgment

W, H = 16, 12
PAN_W, PAN_H = 4096, 108


def build_panorama(seed: int = 11) -> bytes:
    rnd = random.Random(seed)
    col = []
    for x in range(PAN_W):
        seg = x * 4 // PAN_W                    # 四段
        base = 128 + 40 * math.sin(x / 37.0)
        if seg == 0:                            # 平滑
            v = base + 18 * math.sin(x / 9.0)
        elif seg == 1:                          # 细密
            v = base + 22 * math.sin(x / 3.0)
        elif seg == 2:                          # 噪声
            v = base + rnd.uniform(-45, 45)
        else:                                   # 条纹
            v = base + 50 * math.sin(x / 1.7)
        col.append(max(0, min(255, int(v))))
    px = bytearray()
    for y in range(PAN_H):
        for x in range(PAN_W):
            band = 14 * math.sin((x + 3 * y) / 53.0)
            px.append(max(0, min(255, col[x] + int(band))))
    return bytes(px)


PAN = build_panorama()


def frame_at(angle: float, drift: bool = True, noise: int = 0,
             rnd: random.Random | None = None) -> bytes:
    x0 = int(round(angle * 4)) % PAN_W
    y0 = (PAN_H - H) // 2
    if drift:
        y0 += int(6 * math.sin(angle / 45.0))
    y0 = max(0, min(PAN_H - H, y0))
    out = bytearray()
    for y in range(H):
        row = (y0 + y) * PAN_W
        for x in range(W):
            k = row + (x0 + x) % PAN_W
            v = PAN[k]
            if noise and rnd is not None:
                v = max(0, min(255, v + rnd.randint(-noise, noise)))
            out.append(v)
    return bytes(out)


def run(noise: int = 0, passes: int = 2, step: int = 5):
    rnd = random.Random(5)
    j = Judgment(Ard())
    angles = list(range(0, 360, step))
    per_pass = []
    t = 0
    for p in range(passes):
        m = g = 0
        for a in angles:
            res = j.judge_frame("F", t, frame_at(a, noise=noise, rnd=rnd),
                                W, H, angle=float(a))
            m += sum(1 for r in res if r[0] == "A")
            g += sum(1 for r in res if r[0] == "gap")
            t += 1
        per_pass.append((m, g))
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
    return {
        "noise": noise,
        "passes": per_pass,
        "units": t * 16,
        "modes": len(per_unit),
        "multi": multi,
        "max_angles": max((len(v) for v in per_unit.values()), default=0),
        "c_groups": len(groups),
        "r_records": len(j.record.of("frame")),
    }


def main() -> None:
    print("噪声  圈  匹配     缺口    匹配率   单元模式  多角单元  最多角度  C组")
    for noise in (0, 2, 4):
        r = run(noise=noise)
        for i, (m, g) in enumerate(r["passes"], 1):
            print(f"{noise:>3}  {i}  {m:>6}  {g:>6}  {m/(m+g)*100:>6.1f}%"
                  f"  {r['modes'] if i == len(r['passes']) else '':>8}"
                  f"  {r['multi'] if i == len(r['passes']) else '':>8}"
                  f"  {r['max_angles'] if i == len(r['passes']) else '':>8}"
                  f"  {r['c_groups'] if i == len(r['passes']) else '':>4}")
    print(f"R 记录 {r['r_records']}")


if __name__ == "__main__":
    main()
