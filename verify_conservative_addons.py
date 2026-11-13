# -*- coding: utf-8 -*-
"""守恒系统新增能力的回归守护脚本（八版通用）

覆盖三项新增能力的可证伪断言：
  A. 首次积分 H 解析探测（dynanasys/first_integrals.py）
     - sympy 精确有理秩：a≠0 时 degree<=6 零空间仅常数
     - a=0 正对照必须出现非平凡首次积分
     - 近积分 H 的符号恒等残差 = 0，独立路径逐点残差 < 1e-10
     - 不匹配的系统不得误报 matched
  B. 黏滞 / 停留时间场（dynanasys/conservative.py 第 5 节）
     - groups 拼接长度与 pts 一致，权重非负
     - residence_at 对越界点返回 NaN（不是 0）
     - 小 a 的最长连续驻留游程显著大于大 a（黏滞区分度）
  C. 漂移 / 双峰工具
     - otsu_separation 空样本与常样本不崩、返回值在 [0,1]
     - h_drift_from_pts 对截面上 H 恒定序列给出有限统计量

用法（系统 Python 3.14.4，含 sympy / numba）：
    python verify_conservative_addons.py
成功输出 VERIFY_PASS，失败抛 AssertionError。
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys import parser, conservative as cs, first_integrals as fi  # noqa: E402

EQ = ["dx/dt = a*z", "dy/dt = b*x*(1-x^2) - c*z", "dz/dt = -d*y*(1-y*y)"]
BASE = {"b": 2.0, "c": 3.3, "d": 1.0}
BOUNDS = (-1.5, 1.5, -1.5, 1.5)


def make(a):
    return parser.ODESystem(EQ, params=dict(BASE, a=float(a)))


def check_integrals():
    print("--- A. 首次积分解析探测 ---")
    for a in (0.5, 0.4, 0.002):
        s = make(a)
        pr = fi.polynomial_first_integral_probe(s, 6, exact=True,
                                                control=True)
        assert pr["supported"], "多项式右端应支持探测"
        assert pr["nullity"] == 1, "a≠0 零空间应仅常数, 实得 %r" % pr["nullity"]
        assert not pr["has_nontrivial"], "a≠0 不应有非平凡多项式首次积分"
        assert pr["control_ok"], "a=0 正对照必须复现非平凡首次积分"
        assert pr["control_nullity"] > 1
        ne = fi.canonical_near_integral(s, n_samples=20000)
        assert ne["matched"], "该守恒族应匹配近积分闭合式"
        assert ne["symbolic_residual"] == "0", "符号残差应为 0"
        assert ne["max_pointwise_error"] < 1e-10, \
            "独立路径逐点残差过大: %r" % ne["max_pointwise_error"]
        assert abs(ne["coeffs"]["A"] - a) < 1e-12
        print("  a=%-6g rank=%d/%d nullity=%d control=%d  "
              "maxerr=%.2e  PASS" %
              (a, pr["rank"], pr["n_monomials"], pr["nullity"],
               pr["control_nullity"], ne["max_pointwise_error"]))
    s0 = make(0.0)
    pr0 = fi.polynomial_first_integral_probe(s0, 6, exact=True,
                                             control=False)
    assert pr0["has_nontrivial"], "a=0 可积极限必须检出非平凡首次积分"
    ne0 = fi.canonical_near_integral(s0, n_samples=0)
    assert ne0["matched"] and ne0["dH_str"] == "0", \
        "a=0 时 dH/dt 应恒为 0, 实得 %r" % ne0["dH_str"]
    print("  a=0 正对照: nullity=%d, dH/dt=0  PASS" % pr0["nullity"])
    # 不匹配的系统不得误报
    other = parser.ODESystem(["dx/dt = y", "dy/dt = -x", "dz/dt = -z"],
                             params={})
    neo = fi.canonical_near_integral(other, n_samples=0)
    assert not neo["matched"], "非该守恒族不应误报 matched"
    print("  非该族系统 matched=False  PASS")
    # 报告文本
    rep = fi.format_integral_report(
        fi.polynomial_first_integral_probe(make(0.4), 6),
        fi.canonical_near_integral(make(0.4)), a_value=0.4)
    for key in ("精确有理秩", "正对照", "dH/dt", "零漂移面"):
        assert key in rep, "报告缺少 %s" % key
    print("  报告字段  PASS")


def check_residence():
    print("--- B. 黏滞 / 停留时间场 ---")
    kw = dict(bounds=BOUNDS, plane_var="z", plane_val=0.0,
              direction="up", ng=6, bins=20, t_trans=30.0,
              t_win=120.0, dt=0.01, escape=4.0)
    f = cs.residence_field(make(0.4), **kw)
    assert f["pts"].shape[0] == f["w"].shape[0], "pts 与权重长度不一致"
    assert f["groups"], "groups 不应为空"
    assert f["groups"][-1][1] == f["pts"].shape[0], \
        "groups 末索引应等于拼接长度"
    assert np.all(f["w"] >= 0), "权重含负值"
    assert np.all(f["R"] >= 0), "驻留时间场含负值"
    assert f["stats"]["total_time"] > 0
    print("  groups/权重/R 一致性  PASS  (轨迹=%d 交点=%d)" %
          (len(f["groups"]), f["pts"].shape[0]))
    u0, u1, v0, v1 = f["bounds"]
    uv = f["uv"]
    U, V = f["pts"][:, uv[0]], f["pts"][:, uv[1]]
    inside = (U >= u0) & (U < u1) & (V >= v0) & (V < v1)
    assert inside.any(), "应有落在统计范围内的采样点"
    u, v = U[inside][:3], V[inside][:3]
    r = cs.residence_at(f, u, v)
    assert r is not None and np.all(np.isfinite(r)), "有效点应查到有限驻留时间"
    assert r.min() > 0, "采样点自身所在 bin 的 R 应 > 0"
    rout = cs.residence_at(f, np.array([99.0, -99.0]),
                           np.array([0.0, 0.0]))
    assert np.all(np.isnan(rout)), "越界点必须返回 NaN 而非 0"
    print("  residence_at 有效/越界(NaN)  PASS")
    # 区分度：小 a 的规则/黏滞轨道游程应显著长于大 a
    small = cs.residence_field(make(0.002), **kw)
    large = cs.residence_field(make(0.5), **kw)
    rs = float(np.median(small["runs_max"])) if small["runs_max"] else 0.0
    rl = float(np.median(large["runs_max"])) if large["runs_max"] else 0.0
    assert rs > 3 * max(rl, 1.0), \
        "小 a 黏滞游程应显著大于大 a (实得 %.1f vs %.1f)" % (rs, rl)
    print("  黏滞区分度: a=0.002 run_med=%.1f > a=0.5 run_med=%.1f  PASS"
          % (rs, rl))
    rep = cs.format_residence_report(f)
    for key in ("定义", "占用网格", "黏滞对比度", "连续驻留游程"):
        assert key in rep, "驻留报告缺少 %s" % key
    print("  驻留报告字段  PASS")


def check_tools():
    print("--- C. 漂移 / 双峰工具 ---")
    for v in (np.zeros(0), np.ones(10), np.array([np.nan, np.inf])):
        thr, sep, low = fi.otsu_separation(v)
        assert np.isfinite(thr) and 0.0 <= sep <= 1.0 and 0.0 <= low <= 1.0
    rng = np.random.default_rng(0)
    bimodal = np.concatenate([rng.normal(-3, 0.3, 500),
                              rng.normal(3, 0.3, 500)])
    _, sep_b, _ = fi.otsu_separation(bimodal)
    _, sep_u, _ = fi.otsu_separation(rng.normal(0, 1, 1000))
    assert sep_b > sep_u, "双峰样本分离度应高于单峰"
    print("  otsu_separation 边界/双峰>单峰  PASS (%.3f > %.3f)" %
          (sep_b, sep_u))
    s = make(0.4)
    pts = np.column_stack([rng.uniform(-1, 1, 200),
                           rng.uniform(-1, 1, 200),
                           np.zeros(200)])
    d = fi.h_drift_from_pts(s, pts)
    assert d["n"] == 199 and np.isfinite(d["drift_median"])
    assert d["separation"] is not None and 0 <= d["separation"] <= 1
    print("  h_drift_from_pts  PASS (n=%d, sep=%.3f)" %
          (d["n"], d["separation"]))


def main():
    check_integrals()
    check_residence()
    check_tools()
    print("VERIFY_PASS")


if __name__ == "__main__":
    main()
