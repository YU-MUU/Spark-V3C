V3C 补丁包（2026-12-02）
========================

这个包只包含"自首次上传以来新增或改过的文件"。
把它们放到仓库根目录，覆盖同名文件即可。

一、覆盖（5 个）
----------------
README.md                 加了 DOI 徽章、Paper 小节、Demo 小节、诚实说明
CITATION.cff              加了软件 doi 与论文 preferred-citation
INTRO.en.md               顶部加两块 DOI 徽章
INTRO.zh.md               同上
.gitignore                排除 demo_frames/

二、新增（6 个）
----------------
demo_v3c.py               演示生成脚本
demo_v3c.mp4              演示视频（960×560，308 KB）
demo_v3c.gif              演示动图（720×420，2.7 MB，仓库里最大的文件）
poster.png                README 顶部用的静态图
RELEASE_NOTES_v0.1.0.md   release 正文（存档用，可选）
discussion_welcome.md     Discussion 置顶帖正文（存档用，可选）

三、操作
--------
方式一（网页）：逐个拖到仓库根目录，同名会覆盖。
方式二（命令行）：
    cp -a V3C-patch/* /path/to/Spark-V3C/
    cd /path/to/Spark-V3C
    git add -A && git commit -m "docs: DOI badges, demo, honest note" && git push

四、覆盖后检查
--------------
[ ] 首页顶部有两块 DOI 徽章（Software / Paper）
[ ] Demo 节的图片能显示（poster.png 必须在根目录）
[ ] "Cite this repository" 给出的引用是论文
[ ] 文件列表里没有 demo_frames/

五、如果不确定
--------------
直接解压 V3C-opensource-2026-12-02.tar.gz，用整个目录替换，
然后 git add -A。结果一样，只是会多传几个没变的文件。
