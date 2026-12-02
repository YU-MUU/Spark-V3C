"""V3B：按基础规则重写的判定核心。

规则（设计者定稿，见 internal/设计原句_A-N-Ard-UQ-R.md）：

    A 区    肯定对象 · 肯定的理由 · 否定的理由
            "Ard 不足" 与 "Ard 不足已被知道" 这两类被肯定的认识及其理由
    N 区    被否定的判断本身
    R 区    "否定了某物"这件事的记录

    索引方向
        A 区的否定理由  → N 区的被否定对象   （不搬移对象）
        N 区的被否定判断 → A 区的否定理由   （回答"为什么否定它"）
        A 区的缺口认识  → Ard 坐标          （理由追溯到原始数据）

    运行顺序（六步，不可合并）
        缺口认识 → A/N 判定给方法 → 预期值 → 排序 → 执行 → 奖惩

三件不在架构里的事：
    不给结果定级或累计（没有 count / confidence / stability）
    不设长短期意向的类型
    不写"让系统追求更准的认识"
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple

ZONES = ("S", "F", "M", "P", "H", "T", "D", "R")


def _hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, bytes):
            h.update(p)
        else:
            h.update(str(p).encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- Ard
@dataclass(frozen=True)
class Raw:
    """一份原始数据。属于 A 区：存在本身即被肯定，不经判定。"""

    raw_id: str
    zone: str
    t: int
    payload: bytes
    owner: str = ""     # 属标签
    name: str = ""      # {区划}_{时间}[_后缀]
    sources: tuple = ()  # 构成它的从（向量场单元 → 原始像素）


@dataclass
class Index:
    """一条索引。匹配成功不移动原始数据，只加索引。"""

    kind: str           # "A" / "N" / "X"
    name: str
    targets: tuple
    t: int = 0
    label: str | None = None


class Ard:
    """原始数据区（属于 A 区）。

    属 / 从：
        从 = 原始数据，是索引源
        属 = 发起索引者，给被它索引的所有从一个统一标签
        以该标签，把标签下所有从作为一个整体压缩
    """

    def __init__(self) -> None:
        self.data: dict[str, Raw] = {}
        self.by_zone: dict[str, set[str]] = {z: set() for z in ZONES}
        self.by_owner: dict[str, set[str]] = {}
        self.by_token: dict[str, set[str]] = {}
        self.by_name: dict[str, str] = {}
        self.indexes: list[Index] = []
        # 内容索引：(区, 字节) -> raw 列表。判定用它代替全表扫。
        self.by_content: dict[tuple[str, bytes], list[str]] = {}
        # raw -> 它被哪些 kind 的索引指过。判定查它，O(1)。
        self.index_kinds: dict[str, set[str]] = {}
        self._units_cache: dict[tuple[str, int], set] = {}

    def add(self, zone: str, t: int, payload: bytes, owner: str = "",
            token: str | None = None, name: str = "",
            sources: tuple = ()) -> str:
        if zone not in ZONES:
            raise ValueError(f"unknown zone: {zone!r}")
        rid = _hash(zone, t, payload)
        if rid not in self.data:
            self.data[rid] = Raw(rid, zone, t, bytes(payload), owner,
                                 name, tuple(sources))
            self.by_zone[zone].add(rid)
            self.by_content.setdefault((zone, bytes(payload)), []).append(rid)
            self._units_cache.pop((zone, t), None)
        # 一条"从"可以被多个"属"索引；去重只影响存储，不影响索引
        if owner:
            self.by_owner.setdefault(owner, set()).add(rid)
        if token is not None:
            self.by_token.setdefault(token, set()).add(rid)
        if name and name not in self.by_name:
            self.by_name[name] = rid
        return rid

    # -- 索引：匹配成功不改动原始数据，只加一条索引 ----------------------
    def add_index(self, kind: str, name: str, targets, t: int = 0) -> "Index | None":
        # R 区的条目只被索引一次：已经有人索引过就不再打
        for target in targets:
            raw = self.data.get(target)
            if raw is not None and raw.zone == "R" and self.indexed_by(target):
                return None
        idx = Index(kind, name, tuple(targets), t)
        self.indexes.append(idx)
        for target in targets:
            self.index_kinds.setdefault(target, set()).add(kind)
        return idx

    def equal_in(self, zone: str, payload: bytes) -> list[str]:
        """同区、字节完全相等的已有原始数据。O(1) 查找，不全表扫。"""
        return self.by_content.get((zone, bytes(payload)), [])

    def of_kind(self, kind: str):
        return [i for i in self.indexes if i.kind == kind]

    def indexed_by(self, raw_id: str) -> set[str]:
        return self.index_kinds.get(raw_id, set())

    def name_of(self, raw_id: str) -> str:
        return self.data[raw_id].name if raw_id in self.data else ""

    def raw(self, rid: str) -> Raw:
        return self.data[rid]

    def zone_of(self, rid: str) -> str | None:
        r = self.data.get(rid)
        return r.zone if r else None

    # 属的压缩：同一标签下的所有从，作为一个整体
    def compressed(self, owner: str) -> bytes:
        ids = sorted(self.by_owner.get(owner, ()),
                     key=lambda i: (self.data[i].t, i))
        return b"".join(self.data[i].payload for i in ids)

    def digest(self, owner: str) -> str:
        return _hash(self.compressed(owner))

    def refs(self, owner: str) -> list[str]:
        return sorted(self.by_owner.get(owner, ()))

    # -- 落盘：Ard 要能保留下来 -------------------------------------------
    def dump(self, path: str) -> dict:
        """把原始数据原样写到磁盘：index.json + raw/<id>.bin。"""
        import json
        import os

        os.makedirs(os.path.join(path, "raw"), exist_ok=True)
        index = []
        for rid, r in self.data.items():
            fn = os.path.join("raw", rid + ".bin")
            with open(os.path.join(path, fn), "wb") as f:
                f.write(r.payload)
            index.append({"raw_id": rid, "zone": r.zone, "t": r.t,
                          "owner": r.owner, "file": fn, "size": len(r.payload)})
        meta = {"count": len(self.data),
                "per_zone": {z: len(ids) for z, ids in self.by_zone.items()},
                "per_owner": {o: len(ids) for o, ids in self.by_owner.items()}}
        with open(os.path.join(path, "index.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "items": index}, f, ensure_ascii=False)
        return meta

    @classmethod
    def load(cls, path: str) -> "Ard":
        import json
        import os

        with open(os.path.join(path, "index.json"), encoding="utf-8") as f:
            data = json.load(f)
        ard = cls()
        for it in data["items"]:
            with open(os.path.join(path, it["file"]), "rb") as f:
                payload = f.read()
            ard.add(it["zone"], it["t"], payload, it["owner"])
        return ard


# ---------------------------------------------------------------- 认识
@dataclass
class Rec:
    """一条认识。kind="A" 在 A 区，kind="N" 在 N 区。"""

    id: str
    kind: str                       # "A" / "N"
    zone: str
    t: int
    key: Any = None                 # 这次认识的可比较表示
    gap: bool = False               # 缺口认识：关于 Ardd 不足的肯定
    grounds: list[str] = field(default_factory=list)   # Ard 的 raw id（从）
    owner: str | None = None        # 属标签
    claim_id: str | None = None     # N → 否定理由（反向索引）
    label: str | None = None        # 系统自己形成的标签（读法一）

    @property
    def in_a(self) -> bool:
        return self.kind == "A"


@dataclass
class Claim:
    """否定判断本身。它是一条 A 级知识，理由在 A 区。"""

    id: str
    target: str                 # 被否定的那条认识（N 区）
    reason: str                 # 否定理由的那条认识（A 区）
    t: int


class Judgment:
    """A/N 判定机制。三种输出都是高级认识：

        匹配上            → 复用已有的 A
        匹配不上          → 在 A 区开一条缺口认识（不是 N，不是第三种状态）
        认出但判不成立    → N（旧 A 迁入 N 区，理由在 A 区）
    """

    def __init__(self, ard: Ard | None = None, record: "Record" | None = None,
                 failure_mode: str = "one") -> None:
        self.ard = ard or Ard()
        self.record = record or Record(self.ard)
        self.record.ard = self.ard
        # 层级表：(区, 粒度) -> 字节 -> [(t, raw_id), ...]
        # 粗层单元可能和细层单元字节相同而被 Ard 去重，所以层级归属单独记
        self.level_index: dict[tuple[str, int], dict[bytes, list]] = {}
        self._unit_cache: dict[str, set] = {}
        # 边缘：上下文 -> 下一字节的全部取值（并列全取，不计数）
        self.edges: dict[tuple, set] = {}
        self._last_units: list | None = None
        self._last_mb: int | None = None

        # 比对失败记几条 N 索引：one = 一条（默认）；each = 每次比对都记
        self.failure_mode = failure_mode
        self.recs: dict[str, Rec] = {}
        self.claims: dict[str, Claim] = {}

    # -- 惩罚与奖励：挂在判定事件上 ------------------------------------
    def _rwd(self, kind: str, ref: str) -> None:
        self.record.add("reward", ref, value=reward(kind), note=kind)

    # -- 肯定 --------------------------------------------------------
    def affirm(self, zone: str, t: int, key: Any = None,
               grounds: list[str] | None = None,
               owner: str | None = None) -> Rec:
        rid = _hash("A", zone, t, key)
        rec = Rec(rid, "A", zone, t, key, False,
                  list(grounds or ()), owner)
        self.recs[rid] = rec
        # A 区不绑定奖励：成立一条肯定认识本身不加分
        return rec

    # -- 部分判定：在 Ard 区内按字节相等比 ---------------------------------
    def judge_part(self, zone: str, t: int, name: str, payload: bytes,
                   sources: tuple = ()):
        """一个比对单位的判定。

        规则：
            匹配到被 A 非 Ard 索引的 → A 区加索引
            匹配到裸 Ard            → A 区加索引（Ard 匹配到了 Ard）
            匹配到被 N 区索引的     → N 区加索引
            每次比对不相等          → N 区加一条索引，名字 "原始数据=匹配对象"
            全都不匹配              → 建立"缺口存在"的肯定认识，索引该原始数据
        """
        from .field import cell_name  # 仅用于缺省命名，保持依赖单向
        rid = self.ard.add(zone, t, payload, name=name, sources=sources)
        others = [r for r in self.ard.equal_in(zone, payload) if r != rid]

        if not others:
            compared = [r for r in self.ard.by_zone[zone] if r != rid]
            if compared:
                if self.failure_mode == "each":
                    for r in compared:
                        self.ard.add_index(
                            "N", f"{name}={self.ard.name_of(r)}", (rid,), t)
                else:
                    r = compared[0]
                    self.ard.add_index(
                        "N", f"{name}={self.ard.name_of(r)}", (rid,), t)
            gap = self._open_gap_for(zone, t, name, rid)
            return ("gap", gap)

        a_hit = [r for r in others if "A" in self.ard.indexed_by(r)]
        n_hit = [r for r in others if "N" in self.ard.indexed_by(r)]
        bare = [r for r in others if not self.ard.indexed_by(r)]

        if a_hit or bare:
            target = (a_hit or bare)[0]
            self.ard.add_index("A", name, (target,), t)
            # 方案 A：这份原始数据此前被某条缺口认识索引着，
            # 现在匹配上了，那条"不足"不再成立 → 否定它
            self._close_gaps_on(target, zone, t)
            return ("A", target)
        target = n_hit[0]
        self.ard.add_index("N", name, (target,), t)
        return ("N", target)

    def judge_frame(self, zone: str, t: int, pixels: bytes, w: int, h: int,
                    cells: int = 16, bins: int = 4,
                    angle: float | None = None,
                    predict: bool = False, mb: int | None = None):
        """一帧的整体判定：像素进 Ard，向量场单元逐个判定。

        angle 给定时，角度落到该帧的每个单元上——帧本身只在 R 区留记录。
        """
        from .field import encode_frame, pixel_name, whole_name, cell_name
        px = self.ard.add(zone, t, pixels, name=pixel_name(zone, t))
        units = encode_frame(pixels, w, h, cells, bins)
        results = []
        for k, unit in enumerate(units):
            r = self.judge_part(zone, t, cell_name(zone, t, k), unit,
                                sources=(px,))
            results.append(r)
        matched = [r for r in results if r[0] != "gap"]
        if results:
            # 整帧作为整体记进 R：一条记录 + 一条 R 索引
            self.record.add("frame", f"{zone}_{t}", t,
                            value=(len(matched), len(results)), sources=[px])
            self.ard.add_index("R", f"R_{zone}_{t}", (px,), t)
        if matched and len(matched) < len(results):
            # 整体索引：匹配上的部分 + 没匹配上的部分
            targets = tuple(self.ard.by_name.get(cell_name(zone, t, k))
                            for k, _ in enumerate(results))
            self.ard.add_index("A", whole_name(zone, t),
                               tuple(x for x in targets if x), t)
        if angle is not None:
            self._attach_angle(zone, t, angle, results)
        if predict and self._last_units is not None and mb is not None:
            self._check_prediction(zone, t, units, mb)
        if predict and self._last_units is not None and mb is not None:
            prev = self._last_units
            for k, cur in enumerate(units):
                p = prev[k]
                up = prev[k - 4][0] if k >= 4 else 0
                down = prev[k + 4][0] if k < 12 else 0
                for jx in range(12):
                    self.record_edge(self.key_of(p, jx, self._last_mb or 0,
                                                 up, down), cur[jx], t)
        if predict:
            self._last_units = units
            self._last_mb = mb
        return results

    def _check_prediction(self, zone: str, t: int, units: list,
                          mb: int) -> None:
        """预测对没对。错了只记"认识错误"，不动已经产生的那次认识。"""
        pred = []
        for k in range(len(units)):
            p = self._last_units[k]
            up = self._last_units[k - 4][0] if k >= 4 else 0
            down = self._last_units[k + 4][0] if k < 12 else 0
            pred.append(self.predict_sets(p, self._last_mb or 0, up, down))
        hits = total = 0
        for k, unit in enumerate(units):
            missed = []
            for jx in range(12):
                cand = pred[k][jx]
                if not cand:
                    continue
                total += 1
                if unit[jx] in cand:
                    hits += 1
                else:
                    missed.append(jx)
            if missed:
                rid = self.ard.by_name.get(f"{zone}_{t}_{k}") or \
                    self.ard.by_name.get(f"{zone}_{t}_cell{k}")
                self.record.add("predict_err", zone, t,
                                value=tuple(missed),
                                sources=[rid] if rid else [])
        if total:
            self.record.add("predict", zone, t, value=(hits, total))

    def _attach_angle(self, zone: str, t: int, angle: float,
                      results) -> None:
        """角度落到每个单元上：D 区存一份原始角度，每个单元挂一条 D 索引。

        帧本身不进 D 区——它只在 R 区留一条记录。
        """
        import struct
        self.ard.add("D", t, struct.pack("<f", float(angle)), name=f"D_{t}")
        label = f"D_{round(float(angle), 1)}"
        for k, r in enumerate(results):
            # 匹配上的角度挂到被匹配的那条上，没匹配上的挂到自己身上
            if r[0] in ("A", "N") and r[1]:
                unit = r[1]
            else:
                unit = self.ard.by_name.get(f"{zone}_{t}_cell{k}")
            if unit is not None:
                self.ard.add_index("D", label, (unit,), t)

    def angles_of(self, unit: Any) -> set[float]:
        """这个单元身上带着哪些角度。"""
        out = set()
        for idx in self.ard.indexes:
            if idx.kind == "D" and unit in idx.targets:
                try:
                    out.add(float(idx.name[2:]))
                except ValueError:
                    pass
        return out

    def _close_gaps_on(self, raw_id: str, zone: str, t: int) -> None:
        """被这份原始数据索引着的缺口，现在匹配上了 → 迁入 N。"""
        for idx in list(self.ard.indexes):
            if not (idx.kind == "A" and raw_id in idx.targets):
                continue
            gap = self.recs.get(idx.name)
            if gap is None or not gap.gap or gap.kind != "A":
                continue
            reason = self.affirm(zone, t, key=f"covered:{raw_id}",
                                 grounds=[raw_id])
            self.negate(gap, reason, t=t)

    def link_cross(self, t: int) -> "Index | None":
        """跨区链接：同一内部时间、不同区划的数据两两挂在一起。

        它断言的是共现，不是相等——所以和匹配是两回事。
        """
        raws = [r for z in ZONES if z != "R"
                for r in self.ard.by_zone[z] if self.ard.raw(r).t == t]
        if len({self.ard.raw(r).zone for r in raws}) < 2:
            return None
        return self.ard.add_index("X", f"X_{t}", tuple(raws), t)

    # -- 大概认知：换一档粒度再比一次 -------------------------------------
    def judge_rough(self, zone: str, t: int, pixels: bytes, w: int, h: int,
                    levels=(4, 1)) -> list[dict]:
        """在粗粒度上比一次，只用来许可"大概一样"，不产生缺口。

        粗层匹配成功 → 记一条 rough 记录，并把细层的差异一并记上
        粗层匹配失败 → 只留一条 N 索引，不记缺口
        """
        from .field import encode_levels
        out = []
        fine_now = self._fine_payloads(zone, t)
        for level, units in encode_levels(pixels, w, h, levels=levels).items():
            table = self.level_index.setdefault((zone, level), {})
            for k, unit in enumerate(units):
                name = f"{zone}_{t}_L{level}_{k}"
                rid = self.ard.add(zone, t, unit, name=name)
                prev = [(tt, rr) for tt, rr in table.get(unit, []) if tt != t]
                if prev:
                    old_t, old = max(prev, key=lambda x: x[0])
                    fine_then = self._fine_payloads(zone, old_t)
                    fine_diff = None
                    if fine_now and fine_then and len(fine_now) == len(fine_then):
                        fine_diff = [i for i, (x, y)
                                     in enumerate(zip(fine_now, fine_then))
                                     if x != y]
                    self.record.add(
                        "rough", f"{zone}_L{level}", t,
                        value={"old_t": old_t, "fine_diff": fine_diff,
                               "fine_n": len(fine_now) or None},
                        sources=[rid, old])
                    out.append({"level": level, "unit": k, "with": old,
                                "old_t": old_t, "fine_diff": fine_diff})
                else:
                    self.ard.add_index("N", f"raw={name}", (rid,), t)
                table.setdefault(unit, []).append((t, rid))
        return out

    def _fine_payloads(self, zone: str, t: int) -> list[bytes]:
        """某一时刻该区的细层单元序列。

        从存下来的整帧重新编码得到，而不是去收集单元记录——
        内容寻址会把同字节的单元合并成一条，位置信息就丢了。
        """
        from .field import encode_frame
        rid = self.ard.by_name.get(f"{zone}_{t}_px")
        if rid is not None:
            px = self.ard.data[rid].payload
            if len(px) == 192:
                return list(encode_frame(px, 16, 12))
        return []

    def rough_between(self, zone: str, t: int, level: int) -> list[dict]:
        """查 t 时刻在某一层上和谁"大概一样"，以及细层差在哪。"""
        key = f"{zone}_L{level}"
        out = []
        for e in self.record.of("rough"):
            if e.ref != key or e.t != t:
                continue
            val = e.value if isinstance(e.value, dict) else {}
            out.append({"with": e.sources[1] if len(e.sources) > 1 else None,
                        "old_t": val.get("old_t"),
                        "fine_diff": val.get("fine_diff")})
        return out

    # -- 因果：只认"我干预过"的那一半 -------------------------------------
    def observe_intervention(self, m_raw: str, before_raw: str,
                             after_raw: str, t: int) -> dict:
        """执行动作后，比较前后两份数据，记下哪里变了。

        这是因果的原材料：同一个动作、同一段上下文、变化的是哪些位置。
        """
        b = self.ard.data[before_raw].payload
        a = self.ard.data[after_raw].payload
        n = min(len(a), len(b))
        changed = [i for i in range(n) if a[i] != b[i]]
        if len(a) != len(b):
            changed.extend(range(n, max(len(a), len(b))))
        rid = self.record.add("intervene", m_raw, t, value=tuple(changed),
                              sources=[m_raw, before_raw, after_raw])
        return {"record": rid, "changed": changed}

    def causes(self, m_raw: str, unit: int) -> str:
        """A 导致 B 变了吗？只看记录里有没有支持与反例。

        支持    同一动作、这个位置变过
        反例    同一动作、这个位置没变
        两者都出现时以反例为准（否定优先）。
        """
        seen = False
        for e in self.record.of("intervene"):
            if e.ref != m_raw:
                continue
            if unit in tuple(e.value or ()):
                seen = True
            else:
                return "negate"
        return "affirm" if seen else "none"

    def judge_audio(self, t: int, pcm: bytes, units: int = 4, slices: int = 12):
        """一段音频的整体判定：PCM 进 Ard，声音单元逐个判定。"""
        from .field import audio_units
        rid = self.ard.add("S", t, pcm, name=f"S_{t}")
        results = []
        for k, unit in enumerate(audio_units(pcm, units, slices)):
            results.append(self.judge_part("S", t, f"S_{t}_{k}", unit,
                                           sources=(rid,)))
        matched = [r for r in results if r[0] != "gap"]
        if matched:
            # 整段声音被肯定：它进入可匹配池
            self.ard.add_index("A", f"S_{t}_pcm", (rid,), t)
        if matched and len(matched) < len(results):
            targets = tuple(self.ard.by_name.get(f"S_{t}_{k}")
                            for k in range(len(results)))
            self.ard.add_index("A", f"S_{t}_whole",
                               tuple(x for x in targets if x), t)
        return results

    # -- 动作库回退 -------------------------------------------------------
    def bootstrap_methods(self, gap: Rec) -> list:
        """动作库回退：没有任何映射可用时，至少还能动。

        库里的动作也是候选，也参与定价与记录，失败多了会被排到后面。
        """
        out = []
        for i, action in enumerate(ACTION_LIBRARY):
            m = Method(f"lib{i}", action, gap.id)
            m.judged = "proposed"
            m.predicted = None
            m.source = "library"
            out.append(m)
        return out

    def _open_gap_for(self, zone: str, t: int, name: str, rid: str) -> Rec:
        gid = _hash("GAP", zone, t, name)
        partners = [r for z in ZONES if z != "R" and z != zone
                    for r in self.ard.by_zone[z] if self.ard.raw(r).t == t]
        gap = Rec(gid, "A", zone, t, Q_PREFIX + name, True,
                  [rid] + partners[:2], None)
        self.recs[gid] = gap
        self.ard.add_index("A", gap.id, (rid,), t)
        self.record.add("gap_open", gid, t, f"zone={zone} unit={name}")
        self._rwd("contradiction", gid)      # 问题产生 −1
        return gap

    # -- 相似组（C）：已索引的 Ard 之间找最相似的 -------------------------
    def indexed_in(self, pool: str, zone: str) -> list[str]:
        """某个池（A / N）里、某个区的已索引 Ard。

        只看"已经认出来的东西"，未索引的原始数据不参与相似匹配。
        R 区只记录判定，不参与匹配。
        """
        if pool not in ("A", "N", "M"):
            return []
        out = []
        if pool == "M":
            # M 区里的普通 Ard：自身的运动状态，方法库条目不算
            for r in self.ard.by_zone["M"]:
                name = self.ard.raw(r).name or ""
                if name.endswith("_state") and self.ard.indexed_by(r):
                    out.append(r)
            return out
        for r in self.ard.by_zone[zone]:
            if pool in self.ard.indexed_by(r):
                out.append(r)
        return out

    def most_similar(self, raw_id: str, pool: str, zone: str) -> str | None:
        """在同池同区里找最相似的那一个（按 Jaccard）。"""
        raw = self.ard.data[raw_id]
        mine = self._unit_set(raw_id)
        best, best_sim = None, -1.0
        for other in self.indexed_in(pool, zone):
            if other == raw_id:
                continue
            o = self.ard.data[other]
            if len(o.payload) != len(raw.payload):
                continue          # 不同长度的东西不比
            theirs = self._unit_set(other)
            inter = len(mine & theirs)
            union = len(mine | theirs)
            if inter == 0:
                continue          # 一个共同单元都没有，谈不上相似
            sim = inter / union if union else 0.0
            if sim > best_sim:
                best, best_sim = other, sim
        return best

    def _unit_set(self, raw_id: str) -> set:
        """单元集合，带缓存——相似匹配会把同一个对象比很多次。"""
        hit = self._unit_cache.get(raw_id)
        if hit is not None:
            return hit
        from .field import encode_frame
        raw = self.ard.data[raw_id]
        out = (set(encode_frame(raw.payload, 16, 12))
               if len(raw.payload) == 192 else set(raw.payload))
        self._unit_cache[raw_id] = out
        return out

    def best_mates(self, raw_id: str, pool: str, zone: str | None = None) -> list[str]:
        """同池同区里相似度最高的那些（并列全取）。"""
        raw = self.ard.data[raw_id]
        zone = raw.zone if zone is None else zone
        mine = self._unit_set(raw_id)
        scored = []
        for other in self.indexed_in(pool, zone):
            if other == raw_id:
                continue
            o = self.ard.data[other]
            if len(o.payload) != len(raw.payload):
                continue
            theirs = self._unit_set(other)
            inter = len(mine & theirs)
            if inter == 0:
                continue
            union = len(mine | theirs)
            scored.append((inter / union if union else 0.0, other))
        if not scored:
            return []
        top = max(s for s, _ in scored)
        return sorted(r for s, r in scored if s == top)

    def form_c(self, raw_id: str, pool: str = "A", t: int | None = None) -> str | None:
        """给一个已索引的 Ard 建一条 C 索引：它和它最相似的那一个成组。

        每次建的是"一对"，不和已有组合并——所以一个 Ard 会属于多条 C。
        多条 C 通过共享成员连成一簇，簇里"一直在"的那些才是整体（W）。
        """
        if pool not in ("A", "N", "M"):
            return None
        raw = self.ard.data[raw_id]
        t = raw.t if t is None else t
        mates = self.best_mates(raw_id, pool, raw.zone)
        if not mates:
            return None
        targets = tuple(sorted({raw_id, *mates}))
        cid = f"{C_PREFIX}{_hash(pool, *targets)}"
        if not any(i.name == cid for i in self.ard.indexes):
            self.ard.add_index(pool, cid, targets, t)
            self.record.add("c_group", cid, t, sources=list(targets))
        return cid

    def c_of(self, raw_id: str) -> list[str]:
        """这个 Ard 属于哪些 C 组。"""
        return [i.name for i in self.ard.indexes
                if i.name.startswith(C_PREFIX) and raw_id in i.targets]

    def methods_of_c(self, cid: str) -> list[str]:
        """C 组下所有 Ard 的 M 映射——方法库里的那些。

        这些映射是派生出来的（成员各自的 M 映射），不重复存储。
        """
        idx = next((i for i in self.ard.indexes if i.name == cid), None)
        if idx is None:
            return []
        out = []
        for r in idx.targets:
            for m in self.m_of(r):
                if m not in out:
                    out.append(m)
        return out

    def methods_for(self, raw_id: str) -> list[str]:
        """问题命中某个 C 组时：该组下所有方法库 Ard 的方法直接进清单。"""
        out = []
        for cid in self.c_of(raw_id):
            for m in self.methods_of_c(cid):
                if m not in out:
                    out.append(m)
        return out

    # -- 整体（W）：一簇 C 组里一直在的那些 Ard ---------------------------
    def c_clusters(self) -> list[list]:
        """把共享成员（或传递共享成员）的 C 组并成一簇。"""
        groups = [i for i in self.ard.indexes if i.name.startswith(C_PREFIX)]
        n = len(groups)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        sets = [set(g.targets) for g in groups]
        for a in range(n):
            for b in range(a + 1, n):
                if sets[a] & sets[b]:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
        out: dict[int, list] = {}
        for i in range(n):
            out.setdefault(find(i), []).append(groups[i])
        return list(out.values())

    def form_wholes(self, min_members: int = 2) -> list[str]:
        """一条 C 组（成员 ≥ 2）作为一个整体，在 A 区加 W 索引。

        W 不是"组之间共有的部分"，而是"这一类本身"——形状的最小单位。
        """
        made = []
        for g in self.ard.indexes:
            if not g.name.startswith(C_PREFIX):
                continue
            if len(g.targets) < min_members:
                continue
            name = f"{W_PREFIX}{_hash(g.kind, *sorted(g.targets))}"
            if any(i.name == name for i in self.ard.indexes):
                continue
            t = min(self.ard.raw(r).t for r in g.targets)
            self.ard.add_index("A", name, g.targets, t)
            self.record.add("whole", name, t, value=len(g.targets),
                            sources=list(g.targets))
            made.append(name)
        return made

    def wholes(self) -> list[str]:
        return [i.name for i in self.ard.indexes
                if i.name.startswith(W_PREFIX)]

    def w_of(self, raw_id: str) -> list[str]:
        return [i.name for i in self.ard.indexes
                if i.name.startswith(W_PREFIX) and raw_id in i.targets]

    # -- 想象：从记录里长出来的转移 ---------------------------------------
    def record_transition(self, prev: str, m: str, nxt: str, t: int) -> str:
        """记一条转移：在 prev 这个形状 + m 这个运动状态下，接下来出现了 nxt。

        这不是物理公式，只是"上次这样之后，出现了那样"。
        """
        key = _hash(prev, m)
        self.record.add("transition", key, t, value=nxt,
                        sources=[prev, m, nxt])
        return key

    def predict(self, prev: str, m: str) -> list[str]:
        """想象：给定形状和运动状态，接下来会是什么。

        并列全取；没记录过就返回空——不编内容。
        """
        key = _hash(prev, m)
        out = []
        for e in self.record.of("transition"):
            if e.ref == key and e.value not in out:
                out.append(e.value)
        return out

    # -- 边缘：上下文 → 下一字节的候选集合 --------------------------------
    def record_edge(self, ctx: tuple, nxt: int, t: int = 0) -> None:
        """记一条边缘：这个上下文之后出现过哪些下一字节。"""
        self.edges.setdefault(ctx, set()).add(nxt)
        self.record.add("edge", _hash(*ctx), t, value=nxt,
                        sources=[str(x) for x in ctx])

    def edge_set(self, ctx: tuple) -> set:
        return self.edges.get(ctx, set())

    def key_of(self, unit: bytes, j: int, mb: int,
               up: int = 0, down: int = 0, ctx: int = 4) -> tuple:
        b = unit[j]
        left = unit[max(0, j - 1)]
        right = unit[min(11, j + 1)]
        if ctx == 2:
            return (j, b, left, right, mb)
        if ctx == 3:
            return (j, b, left, right, up, mb)
        return (j, b, left, right, up, down, mb)

    def predict_sets(self, unit: bytes, mb: int, up: int = 0,
                     down: int = 0, ctx: int = 4) -> list[set]:
        """预测一个单元：每个字节给一个候选集合。没见过就是空集。"""
        return [self.edge_set(self.key_of(unit, jx, mb, up, down, ctx))
                for jx in range(12)]

    # -- 方法库：Avc 与 Org ----------------------------------------------
    def method_class(self) -> dict[str, str]:
        """M 区条目的类别：Avc = 执行验证过；Org = 外部给定。"""
        out = {}
        for e in self.record.of("method"):
            out[e.ref] = "Avc" if e.value == "Avc" else "Org"
        return out

    def mark_org(self, m_raw: str, t: int = 0) -> None:
        """把初始动作库的一条登记成 Org。"""
        self.record.add("method", m_raw, t, value="Org")

    def promote(self, m_raw: str, t: int = 0) -> None:
        """Org 的动作解决问题后，在 Avc 建立自己的位置。"""
        self.record.add("method", m_raw, t, value="Avc")

    def avc_methods(self) -> list[str]:
        return [m for m, k in self.method_class().items() if k == "Avc"]

    # -- 标签：由父级压缩产生，系统自己形成，不借人类符号 ------------------
    def compress(self, sources) -> bytes:
        """把一组从压成字节。从可以是原始数据、另一条认识、或一条记录。"""
        chunks = []
        for src in sources:
            if src in self.ard.data:
                chunks.append(self.ard.data[src].payload)
            elif src in self.recs:
                chunks.append(self.compress(self.recs[src].grounds))
            elif src in self.record.by_id:
                chunks.append(self.compress(self.record.by_id[src].sources))
            else:
                chunks.append(str(src).encode("utf-8", "replace"))
        return b"\x1f".join(chunks)

    def signature(self, sources, ref: str | None = None) -> str:
        """标签 = 自身身份的哈希 + 所有从的整体压缩。"""
        material = self.compress(sources)
        if ref:
            material = ref.encode("utf-8", "replace") + b"|" + material
        return "L" + _hash(material)

    def name(self, ref: str) -> str | None:
        """给一条认识或一条记录打标签。只在判定要求时调用。"""
        if ref in self.recs:
            rec = self.recs[ref]
            if rec.label is None:
                rec.label = self.signature(rec.grounds, ref=ref)
            return rec.label
        if ref in self.record.by_id:
            entry = self.record.by_id[ref]
            if entry.label is None:
                self.record.set_label(ref, self.signature(entry.sources, ref=ref))
            return self.record.by_id[ref].label
        return None

    def label_index(self, idx: "Index") -> str:
        """给一条索引打标签：它是它所有从的属。"""
        if idx.label is None:
            idx.label = self.signature(idx.targets, ref=idx.name or idx.kind)
        return idx.label

    def label_gap(self, gap: Rec) -> str:
        """缺口的标签：它索引的原始数据 + 同时刻跨区数据一起压。"""
        return self.signature(gap.grounds, ref=gap.id)

    def label_of(self, ref: str) -> str | None:
        if ref in self.recs:
            return self.recs[ref].label
        if ref in self.record.by_id:
            return self.record.by_id[ref].label
        return None

    # -- 说：说一句话，就是形成一条新的属 --------------------------------
    def say(self, sources, t: int = 0) -> str:
        labels = [self.label_of(s) or self.name(s) or s for s in sources]
        rid = self.record.add("say", sources[0] if sources else "", t,
                              value=list(labels), sources=list(sources))
        return self.record.set_label(rid, self.signature(list(sources), ref=rid))

    def history_statement(self, rec: Rec, t: int = 0) -> dict:
        """就"这条被否定的认识我原先是肯定它的"形成一条陈述。"""
        claim = self.claim_of(rec)
        if claim is None:
            return {}
        entry = self.record.find("negate", rec.id)
        sources = [rec.id, claim.reason] + ([entry.id] if entry else [])
        stmt = self.say(sources, t)
        return {
            "statement": stmt,
            "subject": self.name(rec.id),
            "reason": self.name(claim.reason),
            "event": self.name(entry.id) if entry else None,
            "was": "A",
            "now": rec.kind,
        }

    # -- 双向查询 ----------------------------------------------------
    def open_gaps(self) -> list[Rec]:
        return [r for r in self.recs.values() if r.kind == "A" and r.gap]

    # -- 否定 --------------------------------------------------------
    def negate(self, target: Rec, reason: Rec, t: int = 0) -> Claim:
        """把一条肯定认识判为不成立。

        对象留在 N 区（同一份记录，改 kind），理由留在 A 区，
        R 区记一笔"否定了某物"。
        """
        cid = _hash("CLAIM", target.id, reason.id)
        claim = Claim(cid, target.id, reason.id, t)
        self.claims[cid] = claim
        target.kind = "N"
        target.claim_id = cid
        self.record.add("negate", target.id, t, f"reason={reason.id}")
        if target.gap:
            self._rwd("resolution", target.id)   # 认识使问题减少 +2
        return claim

    def claim_of(self, rec: Rec) -> Claim | None:
        """N → 理由。直接跳，不扫数组。"""
        return self.claims.get(rec.claim_id) if rec.claim_id else None

    def why(self, rec: Rec) -> list:
        """回答"我为什么否定它"：N → 理由 → 理由的 Ard。
        再往下一跳由 reasons_raw() 完成。
        """
        claim = self.claim_of(rec)
        return [] if claim is None else [self.recs[claim.reason]]

    def raw_of(self, rec: Rec) -> list[str]:
        """认识的依据：直接 grounds，或经理由再跳一层。"""
        if rec.grounds:
            return list(rec.grounds)
        return [rid for r in self.why(rec) for rid in r.grounds]

    # -- 方法（A/N 判定给方法）---------------------------------------
    def gap_structure(self, gap: Rec) -> dict:
        """缺口的结构：同一个整体里，哪部分已知、哪部分未知、别的区知道什么。"""
        t = gap.t
        own = gap.grounds[0] if gap.grounds else None
        same = [r for r in self.ard.by_zone[gap.zone]
                if self.ard.raw(r).t == t and r != own]
        known = [r for r in same if "A" in self.ard.indexed_by(r)]
        unknown = [r for r in same if not self.ard.indexed_by(r)]
        cross = [r for z in ZONES if z not in ("R", gap.zone)
                 for r in self.ard.by_zone[z] if self.ard.raw(r).t == t]
        return {
            "own": own,
            "known": known,
            "unknown_peers": unknown,
            "cross": cross,
            "cross_known": [r for r in cross if "A" in self.ard.indexed_by(r)],
        }

    # -- M 区映射：方法从历史映射里来 ------------------------------------
    def link_m(self, raw_id: str, m_raw: str, t: int = 0):
        """把一份数据挂到造成它的 M 区数据上。"""
        return self.ard.add_index("M", f"M_{raw_id}", (raw_id, m_raw), t)

    def m_of(self, raw_id: str) -> list[str]:
        return [i.targets[1] for i in self.ard.indexes
                if i.kind == "M" and i.targets and i.targets[0] == raw_id]

    def units_at(self, zone: str, t: int) -> set:
        """某个时刻某个区的全部单元（作为可比较的集合）。带缓存。"""
        key = (zone, t)
        cached = self.ard._units_cache.get(key)
        if cached is None:
            cached = {self.ard.data[r].payload for r in self.ard.by_zone[zone]
                      if self.ard.data[r].t == t}
            self.ard._units_cache[key] = cached
        return cached

    def candidates_with_m(self) -> list[tuple[str, set]]:
        """所有带 M 映射的对象及其单元集。"""
        out = []
        for idx in self.ard.indexes:
            if idx.kind != "M" or not idx.targets:
                continue
            raw = idx.targets[0]
            if raw not in self.ard.data:
                continue
            r = self.ard.data[raw]
            out.append((raw, self.units_at(r.zone, r.t)))
        return out

    def propose_from_mappings(self, gap: Rec, acc=None, zone: str | None = None):
        """方法清单：从缺口所命中的对象所在的 C 组里来。

        不再按相似度挑选——相似度只用来建 C 组，不用来选方法。
        缺口指向的对象在哪个 C 组，那个组下的方法就进清单。
        """
        acc = acc or {}
        out, seen = [], set()
        for g in gap.grounds:
            for m in self.methods_for(g):
                if m in seen:
                    continue
                seen.add(m)
                out.append({"m": m, "from": g, "value": acc.get(m, 0.0)})
        out.sort(key=lambda x: -x["value"])
        return out

    def propose(self, gap: Rec, actions=None,
                feasible: Callable[[Any, Rec], bool] | None = None):
        """候选从缺口自身的结构产生；只针对未知的那一部分。

        actions 不给时由判定自己生成：
            recover:<缺口名>    只补这一个未匹配的部分
            align:<缺口名>      借助同一时刻已知的另一区数据去补
        """
        struct = self.gap_structure(gap)
        if actions is None:
            actions = [f"recover:{gap.key}"]
            if struct["cross_known"]:
                actions.append(f"align:{gap.key}")
        feasible = feasible or (lambda a, g: False)
        out = []
        for i, action in enumerate(actions):
            ok = bool(feasible(action, gap))
            m = Method(f"m{i}", action, gap.id)
            m.judged = "A" if ok else "N"
            # 判 A = 预计这次能消解这个缺口；判 N = 帮不上，不做，所以没有事件
            m.predicted = "resolution" if ok else None
            m.reason = None if ok else "cannot cover the gap"
            out.append(m)
        return out


# ---------------------------------------------------------------- 方法
@dataclass
class Method:
    """一个候选方法。它不带分数——分数由奖励函数现算。"""

    id: str
    action: Any
    gap_id: str
    judged: str = "proposed"        # proposed / A / N
    predicted: str | None = None    # 预判的事件种类：resolution / completion / contradiction
    reason: str | None = None
    source: str = "external"


# 奖励函数：只有这一张表，只有这一处定义（与 Body/reward.py 一致）
REWARD = {
    "resolution": 2.0,      # 认识使问题减少
    "contradiction": -1.0,  # 问题（Ard 缺口）产生
}
# 没有 completion：A 区不绑定奖励机制。
# None 也不绑定任何区：方案计算里，认识既不减少也不增多问题，就是 0。
SELF_DISCOUNT = 0.1         # 自己给自己发的奖励要打折

# 公共时间基：所有区划的内部时间都以 1/TICK_HZ 秒为一格
TICK_HZ = 30
# 通用起始动作库：没有它、也没有历史映射时，系统无法行动
ACTION_LIBRARY = ("look", "listen", "probe")

# 前缀：用命名区分类别，不新增区
Q_PREFIX = "Q_"        # 缺口（问题）
C_PREFIX = "C_"        # 相似组索引（A 或 N 内）
W_PREFIX = "W_"        # 整体索引：一簇 C 组里一直在的那些 Ard
AVC_PREFIX = "Avc_"    # 方法库：执行验证过的
ORG_PREFIX = "Org_"    # 初始动作库：外部给定的


def reward(kind: str | None, source: str = "external") -> float:
    v = REWARD.get(kind, 0.0)
    return v * SELF_DISCOUNT if source == "self" else v


class MethodBook:
    """方法 → 奖励函数算值 → 取最高 → 执行 → 记账。

    没有单独的"预期值"层：预判的事件种类直接喂给 reward()，
    执行之后把实际的事件种类再喂给同一个 reward() 记账。
    """

    def __init__(self, record: "Record") -> None:
        self.record = record
        self.methods: dict[str, Method] = {}

    def adopt(self, methods) -> list[Method]:
        for m in methods:
            self.methods[m.id] = m
        return list(methods)

    def value(self, m: Method) -> float:
        """这个方法值多少：奖励函数作用在预判的事件种类上。"""
        return reward(m.predicted, m.source)

    def rank(self) -> list[tuple[str, float]]:
        return sorted(((m.id, self.value(m)) for m in self.methods.values()),
                      key=lambda x: -x[1])

    def choose(self) -> Method | None:
        ranked = self.rank()
        return self.methods[ranked[0][0]] if ranked else None

    def settle(self, m: Method, actual: str | None = None) -> None:
        """执行发生。

        奖惩不由"执行了这个动作"产生，而由执行引发的判定事件产生
        （新的肯定、缺口的关闭、矛盾的发现）。这里只留一条执行痕迹。
        """
        self.record.add("execute", m.id,
                        note=f"action={m.action} kind={actual or m.predicted}")


# ---------------------------------------------------------------- R
class RecordEntry(NamedTuple):
    """一条记录。它也是"属"：它的从是它引用的东西。"""

    kind: str
    ref: str
    t: int
    value: Any = None
    note: str = ""
    id: str = ""
    sources: tuple = ()
    label: str | None = None
    raw_id: str = ""


class Record:
    """记录区：数据的存在与调动经历。

    每条记录有 id 和 sources，因此可以被索引、被打标签、被谈论。
    """

    def __init__(self, ard: "Ard" | None = None) -> None:
        self.ard = ard
        self.events: list[RecordEntry] = []
        self.by_id: dict[str, RecordEntry] = {}
        self._seq = 0

    def add(self, kind: str, ref: str, t: int = 0, value: Any = None,
            note: str = "", sources=None) -> str:
        rid = _hash("R", kind, ref, t, len(self.events))
        src = tuple(sources) if sources is not None else ((ref,) if ref else ())
        entry = RecordEntry(kind, ref, t, value, note, rid, src, None, "")
        # R 也是 Ard 里的数据：整条记录按字节存进去
        if self.ard is not None:
            payload = f"{kind}|{ref}|{t}|{value}|{note}".encode("utf-8", "replace")
            raw = self.ard.add("R", t, payload, name=f"R_{self._seq}")
            entry = entry._replace(raw_id=raw)
            self._seq += 1
        self.events.append(entry)
        self.by_id[rid] = entry
        return rid

    def set_label(self, rid: str, label: str) -> str:
        e = self.by_id[rid]
        self.by_id[rid] = e._replace(label=label)
        self.events[self.events.index(e)] = self.by_id[rid]
        return label

    def of(self, kind: str) -> list[RecordEntry]:
        return [e for e in self.events if e.kind == kind]

    def find(self, kind: str, ref: str) -> RecordEntry | None:
        for e in reversed(self.events):
            if e.kind == kind and e.ref == ref:
                return e
        return None


# ---------------------------------------------------------------- 一条完整链路
def run_cycle(frame: bytes, w: int = 16, h: int = 12, t: int = 0,
              zone: str = "F", cells: int = 16, bins: int = 4,
              actions=None, feasible=None, acquire=None):
    """缺口 → A/N 判定给方法 → 奖励函数算值 → 取最高 → 执行 → 奖惩。

    输入是字节：一帧像素。判定在 Ard 内按字节相等做。
        frame     这一帧像素
        acquire   (action) -> (frame2, w2, h2) 或 None，执行结果
    """
    record = Record()
    ard = Ard()
    judge = Judgment(ard, record)

    results = judge.judge_frame(zone, t, frame, w, h, cells, bins)
    gaps = [r[1] for r in results if r[0] == "gap"]
    if not gaps:
        return {"gap": None, "results": results, "chosen": None,
                "record": record, "ard": ard}

    # 缺口按发现顺序处理（L2 撤回：缺口排序不做）
    gap = gaps[0]
    methods = judge.propose(gap, actions, feasible)
    book = MethodBook(record)
    book.adopt(methods)
    chosen = book.choose()

    got = acquire(chosen.action) if acquire and chosen else None
    if got is not None:
        frame2, w2, h2 = got
        judge.judge_frame(zone, t + 1, frame2, w2, h2, cells, bins)
        book.settle(chosen)

    return {
        "gap": gap,
        "results": results,
        "methods": methods,
        "rank": book.rank(),
        "chosen": chosen,
        "record": record,
        "ard": ard,
    }


# ---------------------------------------------------------------- 六区元信息
@dataclass(frozen=True)
class ZoneSpec:
    code: str
    name: str
    unit: str
    rate_hz: float
    qualities: tuple[str, ...]


ZONE_SPECS = {
    "S": ZoneSpec("S", "Sound", "sample", 48000.0,
                  ("音高", "音色", "音节边界", "说话人", "语气")),
    "F": ZoneSpec("F", "Frame", "pixel", 30.0,
                  ("亮度", "色温", "纹理", "遮挡", "运动视差")),
    "M": ZoneSpec("M", "Motion", "sample", 0.0,
                  ("加速度", "转向", "里程", "打滑", "接触冲击")),
    "P": ZoneSpec("P", "Pressure", "Pa", 0.0,
                  ("力度", "硬度", "摩擦", "滑移", "抓握稳定")),
    "H": ZoneSpec("H", "Humidity", "%RH", 0.0,
                  ("含水", "表面潮湿", "结露", "干燥")),
    "T": ZoneSpec("T", "Temperature", "°C", 0.0,
                  ("温度", "热流方向", "危险高温", "低温脆性")),
    "D": ZoneSpec("D", "Direction", "deg", 0.0,
                  ("朝向", "转角", "转向速率", "方位"),),
    # R 也是一种感知：感知到自己想了什么、做了什么
    "R": ZoneSpec("R", "Record", "record", 0.0,
                  ("经历", "迁移", "奖惩", "时间")),
}


# ---------------------------------------------------------------- 整体绑定
class Whole:
    """把一帧像素绑成一个整体：包围盒、面积、中心、标签。"""

    def __init__(self, width: int = 8, height: int = 8) -> None:
        self.width = width
        self.height = height

    def bind(self, frame) -> dict:
        w, h = self.width, self.height
        px = list(frame)[: w * h]
        xs, ys = [], []
        for i, v in enumerate(px):
            if v:
                xs.append(i % w)
                ys.append(i // w)
        if not xs:
            return {"area": 0, "bbox": None, "center": None, "label": None}
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        area = len(xs)
        center = (sum(xs) / area, sum(ys) / area)
        return {"area": area, "bbox": (x0, y0, x1, y1),
                "center": center, "label": f"W{area}"}


# ---------------------------------------------------------------- 传感器 / 执行器
class SensorRing:
    """传感器环形缓冲：值 + 时间戳。"""

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self.items: list[tuple[float, int]] = []

    def push(self, value: float, tick: int) -> bool:
        if len(self.items) >= self.capacity:
            return False
        self.items.append((value, tick))
        return True

    def pop(self):
        return self.items.pop(0) if self.items else None


class ActuatorRing:
    """执行器环形缓冲 + 安全包络 [-100, 100]。"""

    LIMIT = 100

    def __init__(self, capacity: int = 8) -> None:
        self.capacity = capacity
        self.items: list[tuple[float, int]] = []
        self.clamped = 0

    def submit(self, value: float, deadline: int = 0) -> bool:
        v = float(value)
        if v > self.LIMIT:
            v = float(self.LIMIT)
            self.clamped += 1
        elif v < -self.LIMIT:
            v = float(-self.LIMIT)
            self.clamped += 1
        if len(self.items) >= self.capacity:
            return False
        self.items.append((v, deadline))
        return True

    def pop(self):
        return self.items.pop(0) if self.items else None

    def missed(self, now: int) -> int:
        return sum(1 for _, d in self.items if d and now > d)


# ---------------------------------------------------------------- 定时调度
class Scheduler:
    """周期计数器 + 三个周期行为（period / deadline 统计）。"""

    def __init__(self, periods=(1, 3, 5), deadlines=(1, 5, 10)) -> None:
        self.tick = 0
        self.periods = list(periods)
        self.deadlines = list(deadlines)
        self.runs = [0] * len(self.periods)
        self.misses = [0] * len(self.periods)
        self.last = [-99] * len(self.periods)

    def step(self) -> dict:
        self.tick += 1
        due = []
        for i, p in enumerate(self.periods):
            if self.tick - self.last[i] >= p:
                self.last[i] = self.tick
                self.runs[i] += 1
                if self.tick > self.deadlines[i]:
                    self.misses[i] += 1
                due.append(i)
        return {"tick": self.tick, "due": due}


# ---------------------------------------------------------------- 复刻 SparkOS 的启动报告
def _synth_frame(pattern: int, w: int, h: int) -> bytes:
    """造一帧：几种可区分的条纹图案，用来演示判定。"""
    out = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            if pattern == 0:
                out[y * w + x] = 255 if (x // 2) % 2 else 0
            elif pattern == 1:
                out[y * w + x] = 255 if (y // 2) % 2 else 0
            else:
                out[y * w + x] = 0
    return bytes(out)


def runtime_demo(ticks: int = 6) -> dict:
    """尽量对上 SparkOS S4-U 的日志形状。"""
    record = Record()
    ard = Ard()
    judge = Judgment(ard, record)
    w, h = 16, 12

    # 第一帧：全新的东西 → 开缺口
    f0 = _synth_frame(0, w, h)
    r0 = judge.judge_frame("F", 0, f0, w, h)
    gap = next((r[1] for r in r0 if r[0] == "gap"), None)

    # A/N 判定给方法
    methods = judge.propose(gap, ["look", "wait"], lambda a, g: a == "look")
    book = MethodBook(record)
    book.adopt(methods)
    chosen = book.choose()

    # 执行：世界给出同一帧 → 匹配成功 → 缺口按方案 A 迁入 N
    book.settle(chosen)
    r1 = judge.judge_frame("F", 1, f0, w, h)

    # 第二帧：换一种图案 → 新缺口
    f1 = _synth_frame(1, w, h)
    r2 = judge.judge_frame("F", 2, f1, w, h)

    # 就"这条被否定的认识我原先是肯定它的"形成一条陈述
    statement = judge.history_statement(gap, t=3) if gap is not None else {}

    # 传感器 / 执行器 / 调度
    sensor = SensorRing()
    actuator = ActuatorRing()
    sched = Scheduler()
    for _ in range(ticks):
        st = sched.step()
        raw = 80 - (st["tick"] - 1) * 10
        sensor.push(raw, st["tick"])
        actuator.submit(50 - raw, st["tick"])
    actuator.submit(150, 0)
    whole = Whole().bind([0] * 16 + [1] * 8 + [0] * 40)

    a_idx = [i for i in ard.indexes if i.kind == "A"]
    n_idx = [i for i in ard.indexes if i.kind == "N"]
    return {
        "zones": len(ZONE_SPECS),
        "method": book.rank()[0] if book.rank() else None,
        "candidates": len(methods),
        "A": len(a_idx),
        "N": len(n_idx),
        "N2C": sum(1 for r in judge.recs.values()
                   if not r.in_a and judge.claim_of(r) is not None),
        "GND": sum(1 for r in judge.recs.values()
                   if not r.in_a and bool(judge.raw_of(r))),
        "CLAIM": len(judge.claims),
        "SHORT": len(judge.open_gaps()),
        "R": len(record.events),
        "ARD": len(ard.data),
        "clamped": actuator.clamped,
        "whole": whole,
        "gap": gap,
        "statement": statement,
        "record": record,
        "ard": ard,
    }
