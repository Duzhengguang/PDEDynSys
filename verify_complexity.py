# -*- coding: utf-8 -*-
"""复杂性分析精度标定 (verify_complexity.py)

三版各一份。未通过不算 v1.6.0 / v2.6.0 / v3.6.0 完工。

最强交叉验证 = **logistic r=4 三重硬基准**：
    λ₁ (LE) = h_KS (Pesin) = h_top (符号动力学) = ln 2 ≈ 0.693147
三个来源完全不同的指标取同值，不一致必有一处系统性错误。

运行：python verify_complexity.py  (系统 Python 3.14.4，无需 tkinter)
结果同时写 _verify_complexity.log 便于无头环境读取。
"""
import math
import numpy as np
import os

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "_verify_complexity.log")
_results = []


def check(name, ok, detail=""):
    _results.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    line = f"[{mark}] {name}" + (f"  -- {detail}" if detail else "")
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


def orbit_logistic(r, n=120000, x0=0.2):
    x = np.empty(n)
    x[0] = x0
    for i in range(1, n):
        x[i] = r * x[i - 1] * (1.0 - x[i - 1])
    return x


def orbit_tent(n=120000, x0=0.2):
    x = np.empty(n)
    x[0] = x0
    for i in range(1, n):
        v = x[i - 1]
        x[i] = 2.0 * v if v < 0.5 else 2.0 * (1.0 - v)
    return x


def main():
    open(LOG, "w", encoding="utf-8").close()
    from dynanasys import complexity as cx

    ln2 = math.log(2.0)
    tol = 0.02   # 三重基准容差(有限样本)

    # ---------- 1. 三重硬基准：logistic r=4 ----------
    x = orbit_logistic(4.0, 200000)
    lam = float(np.mean(np.log(np.abs(4.0 * (1.0 - 2.0 * x)))))   # λ₁
    sym = cx.symbolize_poincare(x, n_part=2)
    T = cx.transition_matrix(sym, 2)
    htop = cx.topological_entropy(T)                                # h_top
    # h_KS = λ₁ (Pesin, 1D 映射正 LE 即 KS 熵)
    check("logistic r=4: λ₁ ≈ ln2", abs(lam - ln2) < tol,
          f"λ₁={lam:.5f}, ln2={ln2:.5f}")
    check("logistic r=4: h_top ≈ ln2", abs(htop - ln2) < tol,
          f"h_top={htop:.5f}")
    check("logistic r=4: 三重一致 λ₁=h_top", abs(lam - htop) < tol,
          f"Δ={abs(lam-htop):.2e}")

    # ---------- 2. 拓扑熵专线：tent 斜率 2（与 logistic 同源，双保险）----------
    xt = orbit_tent(200000)
    symt = cx.symbolize_poincare(xt, n_part=2)
    htop_t = cx.topological_entropy(cx.transition_matrix(symt, 2))
    check("tent 斜率2: h_top ≈ ln2", abs(htop_t - ln2) < tol,
          f"h_top={htop_t:.5f}")

    # ---------- 3. 排列熵 PE 单调性 ----------
    rng = np.random.default_rng(0)
    noise = rng.uniform(-1, 1, 30000)
    sine = np.sin(np.linspace(0, 60 * 2 * math.pi, 30000))
    pe_noise = cx.permutation_entropy(noise, 6, 1)
    pe_sine = cx.permutation_entropy(sine, 6, 1)
    check("白噪声 PE(m=6) → 1 (上限)", pe_noise > 0.95, f"PE={pe_noise:.4f}")
    check("纯正弦 PE(m=6) 低 (<0.3)", pe_sine < 0.3, f"PE={pe_sine:.4f}")
    check("PE(噪声) > PE(正弦)", pe_noise > pe_sine)

    # 常数序列 PE = 0（单一序模式）
    const = np.full(20000, 0.37)
    pe_c = cx.permutation_entropy(const, 4, 1)
    check("常数序列 PE(m=4)=0", abs(pe_c) < 1e-9, f"PE={pe_c!r}")

    # 小样本 PE 返回 nan（不静默下偏）
    short = orbit_logistic(4.0, 40)
    pe_s = cx.permutation_entropy(short, 6, 1)
    check("小样本 PE(m=6) 返回 nan", pe_s is None or (isinstance(pe_s, float)
          and math.isnan(pe_s)), f"PE={pe_s!r}")

    # ---------- 4. 统计复杂度 C_JS 边界 ----------
    uni = rng.uniform(0, 1, 30000)
    c_uni = cx.statistical_complexity(uni, 4, 1)["C"]
    check("均匀分布 C_JS ≈ 0", abs(c_uni) < 1e-3, f"C={c_uni:.2e}")
    delta = np.zeros(30000)
    c_del = cx.statistical_complexity(delta, 4, 1)["C"]
    check("单点分布 C_JS ≈ 0", abs(c_del) < 1e-3, f"C={c_del:.2e}")
    # 混沌 logistic 的 C_JS 应 > 周期序列
    period = np.tile(np.array([0.0, 0.3, 0.7]), 10000)
    c_per = cx.statistical_complexity(period, 4, 1)["C"]
    c_cha = cx.statistical_complexity(x[:30000], 4, 1)["C"]
    check("C_JS(混沌) > C_JS(周期)", c_cha > c_per,
          f"chaos={c_cha:.4f}, period={c_per:.4f}")

    # ---------- 5. LZ 复杂度单调性 ----------
    lz_noise = cx.lz_complexity(noise)["c_norm"]
    lz_sine = cx.lz_complexity(sine)["c_norm"]
    lz_cha = cx.lz_complexity(x[:30000])["c_norm"]
    check("LZ(噪声) > LZ(正弦)", lz_noise > lz_sine,
          f"noise={lz_noise:.3f}, sine={lz_sine:.3f}")
    check("LZ(混沌) > LZ(正弦)", lz_cha > lz_sine,
          f"chaos={lz_cha:.3f}, sine={lz_sine:.3f}")
    check("LZ 归一化在合理带 (<2)", 0.0 < lz_noise < 2.0,
          f"noise={lz_noise:.3f}")

    # ---------- 6. SampEn / ApEn 有限样本不崩 ----------
    se = cx.sample_entropy(x[:5000], 2, 0.2 * x[:5000].std())
    ae = cx.approx_entropy(x[:5000], 2, 0.2 * x[:5000].std())
    check("SampEn 有限样本有值(非 nan/inf)",
          se is not None and math.isfinite(se), f"SampEn={se!r}")
    check("ApEn 有限样本有值(非 nan/inf)",
          ae is not None and math.isfinite(ae), f"ApEn={ae!r}")

    # ---------- 7. 嵌入辅助 ----------
    W = cx.embed(x[:1000], 3, 2)
    check("embed 形状正确", W.shape == (1000 - (3 - 1) * 2, 3),
          f"{W.shape}  (期望 996×3)")
    mi = cx.mutual_info(x[:4000], 20)
    check("mutual_info 长度 = max_lag", mi.shape == (20,))
    tau, m = cx.auto_embed(x[:8000])
    check("auto_embed 返回合法 τ,m", tau >= 1 and m >= 1, f"τ={tau}, m={m}")

    # ---------- 8. 参数扫描：logistic PE 随 r ----------
    pvals = np.array([3.2, 3.5, 3.8, 4.0])
    pv, yv, nv = cx.scan_complexity(
        lambda r: orbit_logistic(r, 30000), pvals, metric="pe", m=3, tau=1)
    check("scan_complexity 返回长度匹配", yv.shape == pvals.shape)
    check("PE 随 r 增大（周期→混沌）", yv[-1] > yv[0],
          f"PE(3.2)={yv[0]:.3f}, PE(4.0)={yv[-1]:.3f}")

    # ---------- 9. 编排：complexity_profile 端到端 ----------
    res = cx.complexity_profile(x[:5000], m=3, tau=1,
                                metrics=("shannon", "pe", "sampen", "cjs", "lz"))
    need = {"n", "m", "tau", "pe", "cjs_C", "lz", "elapsed"}
    check("complexity_profile 键齐全", need.issubset(res.keys()),
          f"缺 {need - set(res.keys())}")
    check("complexity_profile 给出 C_JS", math.isfinite(res.get("cjs_C", float('nan'))))

    # ---------- 汇总 ----------
    npass = sum(1 for _, ok, _ in _results if ok)
    nfail = len(_results) - npass
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n==== {npass} PASS / {nfail} FAIL (共 {len(_results)}) ====\n")
    print(f"\n==== {npass} PASS / {nfail} FAIL (共 {len(_results)}) ====")
    return nfail == 0


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
