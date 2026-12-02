"""V3C 演示：三维仿真世界里的判定过程，导出 mp4 / gif / 海报。

左边是相机看到的画面，右边是 16 个单元的判定结果：
    绿 = 匹配上（A）
    红 = 缺口
下方是累计统计与预测命中率。
"""
from __future__ import annotations

import math
import os
import subprocess

from PIL import Image, ImageDraw, ImageFont

from Body.field import encode_frame
from Body.v3b import Ard, Judgment
from sim3d import Body, World, render

W, H = 960, 560
VIEW = (64, 48)
SCALE = 9
FPS = 10
SECONDS = 24

BG = (18, 18, 20)
FG = (232, 232, 236)
DIM = (120, 120, 128)
GREEN = (52, 190, 110)
RED = (220, 78, 78)
BLUE = (90, 150, 235)


def font(size: int):
    for path in ("/usr/share/fonts/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main() -> None:
    world, body = World(), Body()
    j = Judgment(Ard())
    dt = 1.0 / FPS
    n = int(SECONDS * FPS)
    os.makedirs("demo_frames", exist_ok=True)
    matched = gaps = 0
    n_c = n_w = 0
    pred_hit = pred_tot = 0
    f_big = font(20)
    f_mid = font(14)
    f_small = font(12)

    for i in range(n):
        t = i * dt
        if t < 6:
            cmd = (math.radians(35), 0.0)
        elif t < 10:
            cmd = (0.0, 0.0)
        elif t < 16:
            cmd = (math.radians(-25), 0.5)
        else:
            cmd = (0.0, 0.2)
        body.step(dt, *cmd)
        frame = render(world, body.yaw, body.pitch, *VIEW)
        deg = math.degrees(body.yaw) % 360
        res = j.judge_frame("F", i, frame, 16, 12,
                            angle=round(deg, 1), predict=(i > 0),
                            mb=int(round(body.yaw_rate * 180 / math.pi / 10)))
        m = sum(1 for r in res if r[0] == "A")
        g = sum(1 for r in res if r[0] == "gap")
        matched += m
        gaps += g
        for e in j.record.of("predict"):
            if e.t == i:
                pred_hit += e.value[0]
                pred_tot += e.value[1]
        if i % 20 == 0 and i > 0:
            for r in j.ard.by_zone["F"]:
                if "_cell" in (j.ard.raw(r).name or "") and j.ard.indexed_by(r):
                    j.form_c(r, "A")
            j.form_wholes()
            n_c = len([x for x in j.ard.indexes if x.name.startswith("C_")])
            n_w = len(j.wholes())
        pred_rate = pred_hit / pred_tot * 100 if pred_tot else 0.0

        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        # 标题
        d.text((24, 16), "V3C  ·  byte-exact recognition", font=f_big, fill=FG)
        d.text((24, 44), "simulated 3D world · no hardware · research prototype",
               font=f_small, fill=DIM)
        # 相机画面
        img = Image.frombytes("L", VIEW, frame).resize(
            (VIEW[0] * SCALE, VIEW[1] * SCALE), Image.NEAREST).convert("RGB")
        canvas.paste(img, (24, 76))
        d.rectangle([24, 76, 24 + VIEW[0] * SCALE - 1,
                     76 + VIEW[1] * SCALE - 1], outline=(60, 60, 66))
        # 右面板：4×4 判定
        gx, gy, cell = 640, 96, 56
        d.text((gx, 76), "16 units", font=f_mid, fill=FG)
        for k in range(16):
            r, c = divmod(k, 4)
            kind = res[k][0]
            color = GREEN if kind == "A" else RED
            x0, y0 = gx + c * cell, gy + r * cell
            d.rounded_rectangle([x0, y0, x0 + cell - 8, y0 + cell - 8],
                                radius=6, fill=color)
        # 角度
        d.text((gx, gy + 4 * cell + 10), f"angle {deg:5.1f}°", font=f_mid, fill=BLUE)
        # 统计
        rate = matched / (matched + gaps) * 100
        y = gy + 4 * cell + 44
        for line in (
            f"matched   {matched:5d}",
            f"gaps      {gaps:5d}",
            f"match     {rate:5.1f}%",
        ):
            d.text((gx, y), line, font=f_small, fill=FG)
            y += 22
        # 概览：C 组 / W / 预测
        d.text((gx, y + 6), "understanding", font=f_small, fill=DIM)
        y += 26
        for line in (
            f"C groups  {n_c:4d}",
            f"W wholes  {n_w:4d}",
            f"predict   {pred_rate:5.1f}%",
        ):
            d.text((gx, y), line, font=f_small, fill=FG)
            y += 20
        # 底部说明
        d.text((24, H - 46), "green = matched (A)    red = gap (data insufficient)",
               font=f_small, fill=DIM)
        d.text((24, H - 26), "judgment is exact byte equality; prediction is a candidate set",
               font=f_small, fill=DIM)
        canvas.save(f"demo_frames/{i:04d}.png")

    # 编码
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", "demo_frames/%04d.png", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "demo_v3c.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", "demo_frames/%04d.png", "-vf",
                    "fps=10,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                    "demo_v3c.gif"], check=True)
    print("mp4:", os.path.getsize("demo_v3c.mp4") // 1024, "KB")
    print("gif:", os.path.getsize("demo_v3c.gif") // 1024, "KB")


if __name__ == "__main__":
    main()
