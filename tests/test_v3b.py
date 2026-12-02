"""V3B：按基础规则重写的判定核心。"""

from __future__ import annotations

import dataclasses
import unittest

from Body.v3b import (ACTION_LIBRARY, C_PREFIX, Q_PREFIX, ZONES, Ard, Judgment, Method,
                      MethodBook, Raw, Rec, Record, run_cycle, ZONE_SPECS,
                      ZoneSpec, Whole, SensorRing, ActuatorRing, Scheduler,
                      runtime_demo)


class TestArd(unittest.TestCase):
    def test_zones(self) -> None:
        # 七区：六个感知模态 + R（感知自己的记录）
        self.assertEqual(ZONES, ("S", "F", "M", "P", "H", "T", "D", "R"))
        ard = Ard()
        for z in ZONES:
            ard.add(z, 0, z.encode(), owner="A:X")
        self.assertEqual(len(ard.data), 8)

    def test_unknown_zone_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Ard().add("UQ", 0, b"x", owner="A:X")

    def test_content_addressed(self) -> None:
        ard = Ard()
        a = ard.add("F", 0, b"same", owner="A:1")
        b = ard.add("F", 0, b"same", owner="A:2")
        self.assertEqual(a, b)            # 同内容同 t 同区 → 同一条
        self.assertEqual(ard.by_owner["A:1"], {a})
        self.assertEqual(ard.by_owner["A:2"], {a})   # 一份从可被多个属索引

    def test_owner_compression(self) -> None:
        """属给统一标签，标签下所有从作为一个整体。"""
        ard = Ard()
        ard.add("F", 2, b"b", owner="A:box")
        ard.add("F", 1, b"a", owner="A:box")
        self.assertEqual(ard.compressed("A:box"), b"ab")   # 按 raw_id 排序后拼接
        self.assertEqual(len(ard.digest("A:box")), 16)
        self.assertEqual(ard.refs("A:box"), sorted(ard.by_owner["A:box"]))

    def test_ard_is_not_judged(self) -> None:
        """原始数据属于 A 区：存在即被肯定，没有"这条数据是否成立"的判断。"""
        fields = {f.name for f in dataclasses.fields(Raw)}
        self.assertNotIn("kind", fields)
        self.assertNotIn("claim_id", fields)


class TestJudgment(unittest.TestCase):
    def setUp(self) -> None:
        self.ard = Ard()
        self.rec = Record()
        self.j = Judgment(self.ard, self.rec)

    def test_match_reuses_existing_raw(self) -> None:
        self.j.judge_part("F", 0, "F_0_cell0", b"same")
        kind, target = self.j.judge_part("F", 1, "F_1_cell0", b"same")
        self.assertEqual(kind, "A")
        self.assertIn("A", self.j.ard.indexed_by(target))

    def test_miss_opens_gap_in_a_zone(self) -> None:
        kind, gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        self.assertEqual(kind, "gap")
        self.assertTrue(gap.gap)
        self.assertEqual(gap.kind, "A")
        self.assertNotEqual(gap.kind, "N")

    def test_gap_is_not_a_zone(self) -> None:
        self.assertNotIn("UQ", ZONES)
        _, gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        self.assertIn(gap.zone, ZONES)

    def test_gap_closed_by_later_match(self) -> None:
        """方案 A：同一份数据后来匹配上了，缺口迁入 N。"""
        _, gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        self.j.judge_part("F", 1, "F_1_cell0", b"x")
        self.assertEqual(gap.kind, "N")
        self.assertIsNotNone(gap.claim_id)
        self.assertEqual(self.j.open_gaps(), [])

    def test_bidirectional_index(self) -> None:
        _, gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        _, target = self.j.judge_part("F", 1, "F_1_cell0", b"x")
        claim = self.j.claim_of(gap)
        self.assertIsNotNone(claim)
        self.assertIn(target, self.j.raw_of(gap))

    def test_negate_keeps_object_where_it_is(self) -> None:
        _, gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        before = gap.id
        self.j.judge_part("F", 1, "F_1_cell0", b"x")
        self.assertEqual(gap.id, before)
        self.assertEqual(gap.kind, "N")

    def test_no_stability_quantification(self) -> None:
        fields = {f.name for f in dataclasses.fields(Rec)}
        for banned in ("count", "confidence", "stability", "score"):
            self.assertNotIn(banned, fields)
        self.assertFalse(hasattr(self.j, "stability"))



class TestMethods(unittest.TestCase):
    def setUp(self) -> None:
        self.rec = Record()
        self.j = Judgment(Ard(), self.rec)
        _, self.gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        self.methods = self.j.propose(
            self.gap, ["look", "wait"],
            lambda a, g: a == "look")

    def test_methods_judged_a_n(self) -> None:
        roles = {m.action: m.judged for m in self.methods}
        self.assertEqual(roles, {"look": "A", "wait": "N"})

    def test_value_does_not_book(self) -> None:
        book = MethodBook(self.rec)
        before = len(self.rec.events)
        book.adopt(self.methods)
        book.value(book.methods["m0"])
        book.rank()
        self.assertEqual(len(self.rec.events), before)  # 算值、排序都不记账
        self.assertEqual(book.value(book.methods["m0"]), 2.0)

    def test_rank_by_expected(self) -> None:
        book = MethodBook(self.rec)
        book.adopt(self.methods)
        self.assertEqual(book.rank()[0][0], "m0")
        self.assertEqual(book.choose().action, "look")

    def test_value_is_reward_function(self) -> None:
        """分值就是奖励函数作用于预判的事件种类，没有第二套评分。"""
        from Body.v3b import reward
        book = MethodBook(self.rec)
        book.adopt(self.methods)
        for m in book.methods.values():
            self.assertEqual(book.value(m), reward(m.predicted, m.source))
        self.assertEqual(book.value(book.methods["m0"]), 2.0)     # resolution
        self.assertEqual(book.value(book.methods["m1"]), 0.0)     # 不做，没有事件

    def test_settle_is_only_a_trace(self) -> None:
        """执行本身不产生奖惩，奖惩由判定事件产生。"""
        book = MethodBook(self.rec)
        book.adopt(self.methods)
        before = len(self.rec.events)
        book.settle(book.methods["m0"])
        added = self.rec.events[before:]
        self.assertEqual([e.kind for e in added], ["execute"])
        self.assertEqual(added[0].value, None)


class TestGapStructure(unittest.TestCase):
    """缺口分成已知一半 / 未知一半；候选只针对未知那一部分。"""

    W, H = 16, 12

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        flat = bytes([0] * (self.W * self.H))
        self.j.judge_frame("F", 0, flat, self.W, self.H)
        second = bytearray(flat)
        for y in range(self.H):
            for x in range(8, self.W):
                second[y * self.W + x] = 255 if (x % 2) else 0
        res = self.j.judge_frame("F", 1, bytes(second), self.W, self.H)
        self.gap = [r[1] for r in res if r[0] == "gap"][0]

    def test_known_and_unknown_parts(self) -> None:
        st = self.j.gap_structure(self.gap)
        self.assertGreater(len(st["known"]), 0)      # 有匹配上的部分
        self.assertIsNotNone(st["own"])              # 没匹配上的那一部分

    def test_propose_targets_only_unknown(self) -> None:
        methods = self.j.propose(self.gap)
        self.assertEqual(len(methods), 1)
        self.assertTrue(methods[0].action.startswith("recover:"))
        self.assertIn(str(self.gap.key), methods[0].action)

    def test_align_added_when_cross_zone_known(self) -> None:
        rid = self.j.ard.add("S", 1, b"audio", name="S_1")
        self.j.ard.add_index("A", "S_1", (rid,), 1)
        actions = [m.action for m in self.j.propose(self.gap)]
        self.assertTrue(any(a.startswith("align:") for a in actions))


class TestMethodFromMappings(unittest.TestCase):
    """方法清单只从 C 组里来，不再按相似度挑选。"""

    def setUp(self) -> None:
        from Body.v3b import Rec

        self.j = Judgment(Ard())
        # 组一：a（带 m1）与 a2 同组
        self.a = self.j.ard.add("F", 0, b"a", name="F_0_a")
        self.a2 = self.j.ard.add("F", 1, b"a", name="F_1_a")
        self.m1 = self.j.ard.add("M", 0, b"m1", name="M_0")
        self.j.link_m(self.a, self.m1, 0)
        # 组二：b 与 b2 同组，与组一没有共同单元
        self.b = self.j.ard.add("F", 2, b"z", name="F_2_b")
        self.b2 = self.j.ard.add("F", 3, b"z", name="F_3_b")
        self.m2 = self.j.ard.add("M", 2, b"m2", name="M_2")
        self.j.link_m(self.b, self.m2, 2)
        for r, t in ((self.a, 0), (self.a2, 1), (self.b, 2), (self.b2, 3)):
            self.j.ard.add_index("A", f"i_{r}", (r,), t)
        self.cid = self.j.form_c(self.a, "A")
        self.j.form_c(self.a2, "A")
        self.j.form_c(self.b, "A")
        self.j.form_c(self.b2, "A")
        self.gap = Rec("g_test", "A", "F", 1, "Q_test", True, [self.a2], None)

    def test_methods_come_from_group(self) -> None:
        out = self.j.propose_from_mappings(self.gap)
        self.assertIn(self.m1, {r["m"] for r in out})

    def test_similarity_no_longer_selects(self) -> None:
        out = self.j.propose_from_mappings(self.gap)
        self.assertNotIn(self.m2, {r["m"] for r in out})

    def test_no_duplicates(self) -> None:
        out = self.j.propose_from_mappings(self.gap)
        self.assertEqual(len({r["m"] for r in out}), len(out))

    def test_sorted_by_incremental_value(self) -> None:
        out = self.j.propose_from_mappings(self.gap, acc={self.m1: 2.0})
        self.assertEqual(out[0]["m"], self.m1)
        self.assertEqual(out[0]["value"], 2.0)


class TestZoneUniformity(unittest.TestCase):
    """除 R 区外，各区沿用同一套：单元、同区比对、整体索引。"""

    def test_audio_units_are_fixed_length(self) -> None:
        import array
        from Body.field import audio_units
        a = array.array("h", [1000, -2000] * 8000)
        units = audio_units(a.tobytes(), units=4)
        self.assertEqual(len(units), 4)
        self.assertTrue(all(len(u) == 12 for u in units))

    def test_audio_judged_like_frame(self) -> None:
        import array
        j = Judgment(Ard())
        pcm = array.array("h", [1000, -2000] * 8000).tobytes()
        r1 = j.judge_audio(0, pcm)
        r2 = j.judge_audio(1, pcm)          # 同样的声音，第二次应匹配
        self.assertEqual(len(r1), 4)
        self.assertTrue(any(x[0] == "gap" for x in r1))
        self.assertTrue(all(x[0] != "gap" for x in r2))

    def test_cross_link_is_x(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, bytes([90] * 192), 16, 12)
        j.ard.add("S", 0, b"pcm", name="S_0")
        idx = j.link_cross(0)
        self.assertIsNotNone(idx)
        self.assertEqual(idx.kind, "X")
        self.assertGreaterEqual(len(idx.targets), 2)
        self.assertEqual(len(j.ard.of_kind("X")), 1)


class TestActionLibrary(unittest.TestCase):
    """动作库回退：没有映射时至少还能动。"""

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        _, self.gap = self.j.judge_part("F", 5, "F_5_cell0", b"zzzz")

    def test_bootstrap_library(self) -> None:
        ms = self.j.bootstrap_methods(self.gap)
        self.assertEqual(len(ms), len(ACTION_LIBRARY))
        self.assertTrue(all(m.source == "library" for m in ms))


class TestGranularityLadder(unittest.TestCase):
    """大概认知 = 换一档粒度再比一次，不是阈值。"""

    BASE = bytes([100] * 192)

    def _changed(self, pos: int) -> bytes:
        b = bytearray(self.BASE)
        b[pos] = 250
        return bytes(b)

    def test_levels_are_fixed_length(self) -> None:
        from Body.field import encode_levels
        d = encode_levels(self.BASE, 16, 12)
        self.assertEqual(sorted(d), [1, 4, 16])
        for n, units in d.items():
            self.assertEqual(len(units), n)
            self.assertTrue(all(len(u) == 12 for u in units))

    def test_rough_matches_while_fine_differs(self) -> None:
        from Body.field import encode_levels
        j = Judgment(Ard())
        b = self._changed(40)
        self.assertNotEqual(encode_levels(self.BASE, 16, 12)[16],
                            encode_levels(b, 16, 12)[16])   # 细层不同
        j.judge_rough("F", 0, self.BASE, 16, 12)
        hits = j.judge_rough("F", 1, b, 16, 12)
        self.assertTrue(hits)
        self.assertTrue(all(h["old_t"] == 0 for h in hits))

    def test_fine_diff_is_retained(self) -> None:
        j = Judgment(Ard())
        b = self._changed(40)
        j.judge_frame("F", 0, self.BASE, 16, 12)
        j.judge_rough("F", 0, self.BASE, 16, 12)
        j.judge_frame("F", 1, b, 16, 12)
        hits = j.judge_rough("F", 1, b, 16, 12)
        self.assertTrue(hits)
        self.assertIsNotNone(hits[0]["fine_diff"])
        self.assertTrue(len(hits[0]["fine_diff"]) > 0)
        q = j.rough_between("F", 1, hits[0]["level"])
        self.assertEqual(q[0]["fine_diff"], hits[0]["fine_diff"])

    def test_rough_does_not_open_gaps(self) -> None:
        j = Judgment(Ard())
        before = len(j.open_gaps())
        j.judge_rough("F", 0, self.BASE, 16, 12)
        self.assertEqual(len(j.open_gaps()), before)
        self.assertTrue(j.ard.of_kind("N"))      # 失败仍留索引


class TestCausation(unittest.TestCase):
    """因果只认"我干预过"的那一半。"""

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        self.m = self.j.ard.add("M", 0, b"act", name="M_0")
        self.before = self.j.ard.add("F", 0, bytes([10] * 192), name="F_0")
        self.after = self.j.ard.add("F", 1, bytes([10] * 100 + [99] * 92),
                                    name="F_1")

    def test_observe_records_changed_positions(self) -> None:
        out = self.j.observe_intervention(self.m, self.before, self.after, 1)
        self.assertEqual(out["changed"], list(range(100, 192)))

    def test_causes_affirm(self) -> None:
        self.j.observe_intervention(self.m, self.before, self.after, 1)
        self.assertEqual(self.j.causes(self.m, 150), "affirm")

    def test_causes_negate_on_counterexample(self) -> None:
        self.j.observe_intervention(self.m, self.before, self.after, 1)
        same = self.j.ard.add("F", 2, bytes([10] * 192), name="F_2")
        self.j.observe_intervention(self.m, self.before, same, 2)  # 反例
        self.assertEqual(self.j.causes(self.m, 150), "negate")

    def test_causes_none_without_record(self) -> None:
        self.assertEqual(self.j.causes(self.m, 150), "none")


class TestAngleOnUnits(unittest.TestCase):
    """角度落到单元上，帧只留 R 记录。"""

    PX = bytes(100 if (x // 3) % 2 else 50 for y in range(12) for x in range(16))

    def test_angle_accumulates_on_matched_unit(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12, angle=30.0)
        j.judge_frame("F", 1, self.PX, 16, 12, angle=31.5)
        rep = j.ard.by_name["F_0_cell0"]
        self.assertEqual(j.angles_of(rep), {30.0, 31.5})

    def test_frame_itself_has_no_angle(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12, angle=30.0)
        px = j.ard.by_name["F_0_px"]
        self.assertEqual(j.angles_of(px), set())

    def test_d_zone_keeps_raw_angle(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12, angle=30.0)
        self.assertEqual(len(j.ard.by_zone["D"]), 1)

    def test_no_angle_means_no_d_data(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12)
        self.assertEqual(len(j.ard.by_zone["D"]), 0)


class TestFrameInR(unittest.TestCase):
    """整帧整体记进 R：一条记录 + 一条 R 索引。"""

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        px = bytes(100 if (x // 3) % 2 else 50
                   for y in range(12) for x in range(16))
        self.j.judge_frame("F", 0, px, 16, 12)
        self.rid = self.j.ard.by_name["F_0_px"]

    def test_r_index_on_frame(self) -> None:
        names = [i.name for i in self.j.ard.indexes if i.kind == "R"]
        self.assertIn("R_F_0", names)

    def test_r_record_of_whole_frame(self) -> None:
        recs = self.j.record.of("frame")
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].value, (0, 16))     # 匹配数 / 单元数

    def test_frame_not_in_a_pool(self) -> None:
        self.assertNotIn(self.rid, self.j.indexed_in("A", "F"))

    def test_r_pool_not_matchable(self) -> None:
        self.assertEqual(self.j.indexed_in("R", "F"), [])
        self.assertIsNone(self.j.form_c(self.rid, "R"))


class TestDirectionZone(unittest.TestCase):
    def test_d_zone_exists(self) -> None:
        self.assertIn("D", ZONES)
        self.assertEqual(ZONE_SPECS["D"].name, "Direction")


class TestCGroups(unittest.TestCase):
    """C：已索引 Ard 之间找最相似的，同组。"""

    def _frame(self, j, t, shift):
        px = bytes(200 if ((x + shift) // 3) % 2 else 60
                   for y in range(12) for x in range(16))
        j.judge_frame("F", t, px, 16, 12)
        return j.ard.by_name[f"F_{t}_px"]

    def test_group_forms_between_indexed(self) -> None:
        j = Judgment(Ard())
        a = self._frame(j, 0, 0)
        b = self._frame(j, 1, 0)
        j.ard.add_index("A", "idx_a", (a,), 0)
        j.ard.add_index("A", "idx_b", (b,), 1)
        ca = j.form_c(a, "A")
        cb = j.form_c(b, "A")
        self.assertIsNotNone(ca)
        self.assertEqual(ca, cb)          # 最相似的那个已在组里 → 加入
        idx = next(i for i in j.ard.indexes if i.name == ca)
        self.assertEqual(len(idx.targets), 2)

    def test_unindexed_not_in_pool(self) -> None:
        j = Judgment(Ard())
        a = self._frame(j, 0, 0)
        self.assertNotIn(a, j.indexed_in("A", "F"))   # 首帧全缺口，未被索引

    def test_multiple_memberships_across_pools(self) -> None:
        j = Judgment(Ard())
        a = self._frame(j, 0, 0)
        b = self._frame(j, 1, 0)
        c = self._frame(j, 2, 1)
        j.ard.add_index("A", "ia", (a,), 0)
        j.ard.add_index("A", "ib", (b,), 1)
        j.ard.add_index("N", "ia_n", (a,), 2)
        j.ard.add_index("N", "ib_n", (b,), 3)
        ca = j.form_c(a, "A")
        cn = j.form_c(a, "N")
        self.assertIsNotNone(ca)
        self.assertIsNotNone(cn)
        self.assertNotEqual(ca, cn)       # 不同池，各自成组

    def test_methods_come_from_group(self) -> None:
        j = Judgment(Ard())
        a = self._frame(j, 0, 0)
        b = self._frame(j, 1, 0)
        j.ard.add_index("A", "ia", (a,), 0)
        j.ard.add_index("A", "ib", (b,), 1)
        cid = j.form_c(a, "A")
        j.form_c(b, "A")
        m = j.ard.add("M", 1, b"act", name="M_1")
        j.link_m(b, m, 1)
        self.assertEqual(j.methods_of_c(cid), [m])
        self.assertEqual(j.methods_for(a), [m])   # 命中组即取组内方法


class TestMethodLibrary(unittest.TestCase):
    """M 区内的 Avc / Org。"""

    def test_org_then_avc(self) -> None:
        j = Judgment(Ard())
        m = j.ard.add("M", 0, b"act", name="M_0")
        j.mark_org(m, 0)
        self.assertEqual(j.method_class()[m], "Org")
        self.assertEqual(j.avc_methods(), [])
        j.promote(m, 3)                    # 解决问题后进 Avc
        self.assertEqual(j.method_class()[m], "Avc")
        self.assertEqual(j.avc_methods(), [m])


class TestGapPrefix(unittest.TestCase):
    def test_gap_carries_q_prefix(self) -> None:
        j = Judgment(Ard())
        _, gap = j.judge_part("F", 0, "F_0_cell0", b"zzzz")
        self.assertTrue(gap.key.startswith(Q_PREFIX))


class TestWholeW(unittest.TestCase):
    """一条 C 组（成员 ≥2）作为一个整体，加 W 索引。"""

    def test_whole_is_the_group(self) -> None:
        j = Judgment(Ard())
        a = j.ard.add("F", 0, b"k", name="a")
        b = j.ard.add("F", 1, b"k", name="b")
        for r, t in ((a, 0), (b, 1)):
            j.ard.add_index("A", f"i{t}", (r,), t)
        cid = j.form_c(a, "A")
        made = j.form_wholes()
        self.assertEqual(len(made), 1)
        idx = next(i for i in j.ard.indexes if i.name == made[0])
        expect = next(i for i in j.ard.indexes if i.name == cid)
        self.assertEqual(set(idx.targets), set(expect.targets))

    def test_whole_is_idempotent(self) -> None:
        j = Judgment(Ard())
        a = j.ard.add("F", 0, b"k", name="a")
        b = j.ard.add("F", 1, b"k", name="b")
        for r, t in ((a, 0), (b, 1)):
            j.ard.add_index("A", f"i{t}", (r,), t)
        j.form_c(a, "A")
        j.form_wholes()
        self.assertEqual(j.form_wholes(), [])

    def test_single_member_group_skipped(self) -> None:
        j = Judgment(Ard())
        a = j.ard.add("F", 0, b"k", name="a")
        j.ard.add_index("A", "C_solo", (a,), 0)
        self.assertEqual(j.form_wholes(), [])

    def test_w_of(self) -> None:
        j = Judgment(Ard())
        a = j.ard.add("F", 0, b"k", name="a")
        b = j.ard.add("F", 1, b"k", name="b")
        for r, t in ((a, 0), (b, 1)):
            j.ard.add_index("A", f"i{t}", (r,), t)
        j.form_c(a, "A")
        j.form_wholes()
        self.assertTrue(j.w_of(a))
        self.assertTrue(j.w_of(b))


class TestPredictionInJudgment(unittest.TestCase):
    """预测落空只算认识错误，已经产生的那次认识不动。"""

    PX = bytes(100 if (x // 3) % 2 else 50 for y in range(12) for x in range(16))

    def test_prediction_recorded(self) -> None:
        j = Judgment(Ard())
        for t in range(3):
            j.judge_frame("F", t, self.PX, 16, 12, predict=True, mb=0)
        self.assertTrue(j.record.of("predict"))

    def test_error_does_not_remove_recognition(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12, predict=True, mb=0)
        j.judge_frame("F", 1, self.PX, 16, 12, predict=True, mb=0)
        other = bytes(255 - v for v in self.PX)
        j.judge_frame("F", 2, other, 16, 12, predict=True, mb=0)
        self.assertTrue(j.record.of("predict_err"))   # 错误被记下
        self.assertTrue(j.ard.by_zone["F"])           # 认识仍在

    def test_recognition_survives_prediction_error(self) -> None:
        j = Judgment(Ard())
        j.judge_frame("F", 0, self.PX, 16, 12, predict=True, mb=0)
        j.judge_frame("F", 1, self.PX, 16, 12, predict=True, mb=0)
        _ = j.judge_frame("F", 2, self.PX, 16, 12, predict=True, mb=0)
        # 正确预测不应产生错误记录
        self.assertFalse(j.record.of("predict_err"))


class TestChain(unittest.TestCase):
    W, H = 16, 12

    def _frame(self, pattern: int) -> bytes:
        out = bytearray(self.W * self.H)
        for y in range(self.H):
            for x in range(self.W):
                if pattern == 0:
                    out[y * self.W + x] = 255 if (x // 2) % 2 else 0
                elif pattern == 1:
                    out[y * self.W + x] = 255 if (y // 2) % 2 else 0
        return bytes(out)

    def test_full_cycle(self) -> None:
        out = run_cycle(
            self._frame(0), self.W, self.H, t=0,
            actions=["look", "wait"],
            feasible=lambda a, g: a == "look",
            acquire=lambda a: (self._frame(0), self.W, self.H) if a == "look" else None,
        )
        self.assertIsNotNone(out["gap"])
        self.assertEqual(out["chosen"].action, "look")
        rewards = {e.note: e.value for e in out["record"].events
                   if e.kind == "reward"}
        self.assertEqual(rewards["contradiction"], -1.0)
        self.assertEqual(rewards["resolution"], 2.0)

    def test_cycle_without_acquire_keeps_gap(self) -> None:
        out = run_cycle(self._frame(0), self.W, self.H, t=0,
                        actions=["look"], feasible=lambda a, g: True,
                        acquire=lambda a: None)
        self.assertEqual(out["gap"].kind, "A")
        self.assertNotIn("execute", [e[0] for e in out["record"].events])

    def test_cycle_with_known_frame_opens_nothing(self) -> None:
        j = Judgment(Ard())
        f = self._frame(0)
        j.judge_frame("F", 0, f, self.W, self.H)
        res = j.judge_frame("F", 1, f, self.W, self.H)
        self.assertTrue(all(r[0] == "A" for r in res))



class TestLabels(unittest.TestCase):
    """读法一：标签由父级压缩产生，系统自己形成，不借人类符号。"""

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        self.raw = self.j.ard.add("F", 0, b"frame", owner="A:x")

    def test_label_absent_until_asked(self) -> None:
        a = self.j.affirm("F", 0, ("cup",), grounds=[self.raw])
        self.assertIsNone(a.label)          # 判定没要求就不打
        self.assertTrue(self.j.name(a.id).startswith("L"))

    def test_label_depends_on_content(self) -> None:
        a = self.j.affirm("F", 0, ("cup",), grounds=[self.raw])
        b = self.j.affirm("F", 1, ("cup",), grounds=[self.raw])
        self.assertNotEqual(self.j.name(a.id), self.j.name(b.id))  # 身份不同

        other = self.j.ard.add("F", 2, b"other", owner="A:x")
        c = self.j.affirm("F", 2, ("cup",), grounds=[other])
        d = self.j.affirm("F", 3, ("cup",), grounds=[self.raw])
        self.assertNotEqual(self.j.compress([self.raw]), self.j.compress([other]))
        self.assertNotEqual(self.j.compress(c.grounds), self.j.compress(d.grounds))

    def test_nested_owner(self) -> None:
        """属下有属：下级的属作为上级的从，被一起压缩。"""
        a = self.j.affirm("F", 0, ("cup",), grounds=[self.raw])
        b = self.j.affirm("F", 1, ("cup", "top"), grounds=[a.id, self.raw])
        flat = self.j.compress([self.raw])
        nested = self.j.compress([b.id])
        self.assertNotEqual(flat, nested)
        self.assertIn(self.j.compress([a.id]), nested)   # 下级整体被包进来

    def test_empty_sources_get_distinct_labels(self) -> None:
        x = self.j.affirm("F", 0, ("a",))
        y = self.j.affirm("F", 1, ("b",))
        self.assertNotEqual(self.j.name(x.id), self.j.name(y.id))

    def test_record_entry_is_referable(self) -> None:
        rid = self.j.record.add("note", "x", 0)
        self.assertIn(rid, self.j.record.by_id)
        self.assertIsNotNone(self.j.name(rid))
        self.assertIsNotNone(self.j.label_of(rid))


class TestIndexLabels(unittest.TestCase):
    """标签接到索引层：一条索引是它所有从的属。"""

    def setUp(self) -> None:
        self.j = Judgment(Ard())
        self.j.ard.add("S", 0, b"audio", name="S_0")
        _, self.gap = self.j.judge_part("F", 0, "F_0_cell0", b"abcd")

    def test_index_gets_label(self) -> None:
        idx = self.j.ard.indexes[0]
        label = self.j.label_index(idx)
        self.assertTrue(label.startswith("L"))
        self.assertEqual(label, self.j.label_index(idx))     # 稳定

    def test_different_targets_different_labels(self) -> None:
        a = self.j.ard.add("F", 5, b"aaaa", name="F_5_a")
        b = self.j.ard.add("F", 6, b"bbbb", name="F_6_b")
        ia = self.j.ard.add_index("A", "i_a", (a,), 5)
        ib = self.j.ard.add_index("A", "i_b", (b,), 6)
        self.assertNotEqual(self.j.label_index(ia), self.j.label_index(ib))

    def test_gap_label_includes_cross_zone(self) -> None:
        label = self.j.label_gap(self.gap)
        self.assertTrue(label.startswith("L"))
        # 缺口标签和任何一条索引的标签都不同
        self.assertNotIn(label, [self.j.label_index(i) for i in self.j.ard.indexes])


class TestHistoryStatement(unittest.TestCase):
    def setUp(self) -> None:
        self.j = Judgment(Ard())
        _, self.gap = self.j.judge_part("F", 0, "F_0_cell0", b"x")
        self.j.judge_part("F", 1, "F_1_cell0", b"x")

    def test_statement_labels_are_distinct(self) -> None:
        st = self.j.history_statement(self.gap, t=2)
        labels = {st["subject"], st["reason"], st["event"], st["statement"]}
        self.assertEqual(len(labels), 4)

    def test_statement_reports_transition(self) -> None:
        st = self.j.history_statement(self.gap, t=2)
        self.assertEqual(st["was"], "A")
        self.assertEqual(st["now"], "N")
        self.assertTrue(any(e.kind == "say" and e.label == st["statement"]
                            for e in self.j.record.events))

    def test_no_statement_without_claim(self) -> None:
        rec = self.j.affirm("F", 9, ("x",))
        self.assertEqual(self.j.history_statement(rec), {})



class TestArdOnDisk(unittest.TestCase):
    def test_dump_and_load(self) -> None:
        import tempfile
        ard = Ard()
        raw_id = ard.add("F", 0, b"frame", owner="A:frame")
        ard.add("S", 0, b"audio", owner="A:audio")
        with tempfile.TemporaryDirectory() as tmp:
            meta = ard.dump(tmp)
            self.assertEqual(meta["count"], 2)
            back = Ard.load(tmp)
        self.assertEqual(sorted(back.data), sorted(ard.data))
        self.assertEqual(back.raw(raw_id).payload, b"frame")
        self.assertEqual(len(back.by_zone["S"]), 1)


class TestIngestKeys(unittest.TestCase):
    def test_encoding_is_deterministic(self) -> None:
        from Body.field import encode_frame
        px = bytes((i * 7) % 256 for i in range(16 * 12))
        self.assertEqual(encode_frame(px, 16, 12), encode_frame(px, 16, 12))


class TestField(unittest.TestCase):
    def test_unit_shape(self) -> None:
        from Body.field import encode_frame
        px = bytes([0] * (16 * 12))
        units = encode_frame(px, 16, 12, cells=16, bins=4)
        self.assertEqual(len(units), 16)
        self.assertEqual({len(u) for u in units}, {12})

    def test_resolution_independent_length(self) -> None:
        """输入端分辨率不同，单元字节长度不变。"""
        from Body.field import encode_frame
        a = encode_frame(bytes([9] * (16 * 12)), 16, 12)
        b = encode_frame(bytes([9] * (64 * 48)), 64, 48)
        self.assertEqual(len(a[0]), len(b[0]))

    def test_flat_frame_has_no_gradient(self) -> None:
        from Body.field import encode_frame
        units = encode_frame(bytes([7] * (16 * 12)), 16, 12)
        self.assertEqual(set(units[0]), {0})

    def test_cells_must_be_square(self) -> None:
        from Body.field import encode_frame
        with self.assertRaises(ValueError):
            encode_frame(bytes(16 * 12), 16, 12, cells=15)


class TestPartJudgment(unittest.TestCase):
    def setUp(self) -> None:
        self.j = Judgment(Ard())

    def test_first_occurrence_is_gap(self) -> None:
        kind, gap = self.j.judge_part("F", 0, "F_0_cell0", b"abcd")
        self.assertEqual(kind, "gap")
        self.assertTrue(gap.gap)

    def test_second_occurrence_matches_a(self) -> None:
        self.j.judge_part("F", 0, "F_0_cell0", b"abcd")
        kind, target = self.j.judge_part("F", 1, "F_1_cell0", b"abcd")
        self.assertEqual(kind, "A")          # 匹配到被 A 索引的原始数据
        self.assertIn("A", self.j.ard.indexed_by(target))

    def test_match_does_not_move_raw(self) -> None:
        """匹配成功只在 A 区加索引，原始数据仍留在 Ard。"""
        self.j.judge_part("F", 0, "F_0_cell0", b"abcd")
        kind, target = self.j.judge_part("F", 1, "F_1_cell0", b"abcd")
        self.assertIn(target, self.j.ard.by_zone["F"])
        self.assertEqual(self.j.ard.raw(target).zone, "F")

    def test_failure_records_n_index(self) -> None:
        self.j.judge_part("F", 0, "F_0_cell0", b"aaaa")
        self.j.judge_part("F", 1, "F_1_cell0", b"bbbb")
        n_idx = [i for i in self.j.ard.indexes if i.kind == "N"]
        self.assertTrue(n_idx)
        self.assertIn("=", n_idx[0].name)     # "原始数据=匹配对象"

    def test_failure_mode_each(self) -> None:
        j = Judgment(Ard(), failure_mode="each")
        j.judge_part("F", 0, "F_0_cell0", b"aaaa")
        j.judge_part("F", 0, "F_0_cell1", b"bbbb")
        j.judge_part("F", 1, "F_1_cell0", b"cccc")
        n_one = len([i for i in j.ard.indexes if i.kind == "N"])

        j2 = Judgment(Ard(), failure_mode="one")
        j2.judge_part("F", 0, "F_0_cell0", b"aaaa")
        j2.judge_part("F", 0, "F_0_cell1", b"bbbb")
        j2.judge_part("F", 1, "F_1_cell0", b"cccc")
        n_two = len([i for i in j2.ard.indexes if i.kind == "N"])
        self.assertGreater(n_one, n_two)

    def test_judge_frame_links_units_to_pixels(self) -> None:
        self.j.judge_frame("F", 0, bytes([3] * (16 * 12)), 16, 12)
        px = self.j.ard.by_name["F_0_px"]
        cell = self.j.ard.by_name["F_0_cell0"]
        self.assertEqual(self.j.ard.raw(cell).sources, (px,))

    def test_partial_match_creates_whole_index(self) -> None:
        """半帧匹配、半帧陌生 → 整体索引出现（缺口的结构来源）。"""
        w, h = 16, 12
        # 左半平坦、右半条纹
        frame_a = bytearray(w * h)
        for y in range(h):
            for x in range(8, w):
                frame_a[y * w + x] = 255 if (x % 2) else 0
        self.j.judge_frame("F", 0, bytes(frame_a), w, h)
        # 左半仍平坦（应匹配）、右半改成另一种条纹（应陌生）
        frame_b = bytearray(frame_a)
        for y in range(h):
            for x in range(8, w):
                frame_b[y * w + x] = 0 if (x % 2) else 255
        res = self.j.judge_frame("F", 1, bytes(frame_b), w, h)
        kinds = {r[0] for r in res}
        self.assertIn("A", kinds)
        self.assertIn("gap", kinds)
        self.assertIn("F_1", [i.name for i in self.j.ard.indexes])


class TestZones(unittest.TestCase):
    def test_specs_cover_zones(self) -> None:
        self.assertEqual(set(ZONE_SPECS), set(ZONES))
        for z in ZONES:
            self.assertIsInstance(ZONE_SPECS[z], ZoneSpec)
            self.assertTrue(ZONE_SPECS[z].qualities)


class TestWhole(unittest.TestCase):
    def test_bind_bbox(self) -> None:
        frame = [0] * 64
        frame[8 * 2 + 3] = 1          # (3,2)
        frame[8 * 5 + 6] = 1          # (6,5)
        out = Whole().bind(frame)
        self.assertEqual(out["area"], 2)
        self.assertEqual(out["bbox"], (3, 2, 6, 5))
        self.assertEqual(out["label"], "W2")

    def test_empty_frame(self) -> None:
        out = Whole().bind([0] * 64)
        self.assertIsNone(out["label"])
        self.assertEqual(out["area"], 0)


class TestRings(unittest.TestCase):
    def test_sensor_capacity(self) -> None:
        s = SensorRing(capacity=2)
        self.assertTrue(s.push(1.0, 1))
        self.assertTrue(s.push(2.0, 2))
        self.assertFalse(s.push(3.0, 3))
        self.assertEqual(s.pop(), (1.0, 1))

    def test_actuator_clamp(self) -> None:
        a = ActuatorRing()
        a.submit(150)
        a.submit(-150)
        self.assertEqual(a.items[0][0], 100.0)
        self.assertEqual(a.items[1][0], -100.0)
        self.assertEqual(a.clamped, 2)

    def test_actuator_deadline(self) -> None:
        a = ActuatorRing()
        a.submit(10, deadline=3)
        self.assertEqual(a.missed(5), 1)
        self.assertEqual(a.missed(2), 0)


class TestScheduler(unittest.TestCase):
    def test_periods(self) -> None:
        s = Scheduler()
        due = [s.step()["due"] for _ in range(4)]
        self.assertEqual(due[0], [0, 1, 2])    # 首拍全跑
        self.assertEqual(due[1], [0])          # period 1
        self.assertEqual(due[2], [0])          # period 1
        self.assertEqual(due[3], [0, 1])       # period 1 + period 3


class TestRuntime(unittest.TestCase):
    def test_report_shape(self) -> None:
        r = runtime_demo()
        self.assertEqual(r["zones"], 8)
        self.assertEqual(r["gap"].kind, "N")   # 第一帧的缺口已被后来的匹配关闭
        self.assertGreater(r["SHORT"], 0)      # 第二帧换了图案，新缺口仍开着
        self.assertGreaterEqual(r["GND"], 1)   # 理由能回到 Ard
        self.assertEqual(r["whole"]["label"], "W8")
        self.assertEqual(r["clamped"], 1)

    def test_no_uq_anywhere(self) -> None:
        r = runtime_demo()
        self.assertNotIn("UQ", r)
        self.assertNotIn("uq", {k.lower() for k in r})


if __name__ == "__main__":
    unittest.main()
