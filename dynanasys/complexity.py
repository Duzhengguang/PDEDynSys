# -*- coding: utf-8 -*-
"""动力系统时间序列的复杂性分析 (Complexity Analysis)

第一批指标（信息论族 + 拓扑熵专线），全部直接作用于**标量时间序列**，
与整数阶 / 分数阶 / SDE 系统都无关 —— 这是第一批选它们的主要理由：
它们不依赖 Lyapunov 谱的积分算法，分数阶与随机系统的 C_JS / PE / SampEn
都可正常计算。

设计原则
--------
- **零外部依赖**：只用 numpy（距离计数走 numpy 分块，不依赖 scipy），
  便于三版字节一致、整文件复制。
- **嵌入与指标解耦**：所有指标都吃一个 1D 数组；庞加莱返回映射 / 某变量
  x(t) 由调用方准备好后传进来，本模块不碰 engine。
- **小样本不静默**：N < 5·m! 时 PE / C_JS 返回 nan 并带明确提示，
  不返回一个系统性下偏的值。

API 概览
--------
预处理      embed / mutual_info / false_nearest_neighbors / auto_embed
信息论族    shannon_entropy / ordinal_patterns / permutation_entropy /
            sample_entropy / approx_entropy / statistical_complexity /
            lz_complexity
拓扑熵专线  symbolize_poincare / transition_matrix / topological_entropy
B8 混沌量化  test_01 / correlation_dimension / iaaft_surrogate /
            surrogate_test
编排&报告   complexity_profile / scan_complexity / format_complexity_report /
            plot_ch_plane / plot_metric_scan
"""
import math
import numpy as np

__all__ = [
    "embed", "mutual_info", "false_nearest_neighbors", "auto_embed",
    "shannon_entropy", "ordinal_patterns", "permutation_entropy",
    "sample_entropy", "approx_entropy", "statistical_complexity",
    "lz_complexity", "symbolize_poincare", "transition_matrix",
    "topological_entropy", "complexity_profile", "scan_complexity",
    "format_complexity_report", "plot_ch_plane", "plot_metric_scan",
    "test_01", "correlation_dimension", "iaaft_surrogate",
    "surrogate_test",
]

_LOG2 = math.log(2.0)
_EPS = 1e-300


# ======================================================================
# 0. 公共工具
# ======================================================================
def _fd_bins(x):
    """Freedman–Diaconis 分箱数（连续量直方图用）"""
    x = np.asarray(x, float)
    n = x.size
    if n < 4:
        return max(2, int(math.sqrt(n))) if n else 2
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    bw = 2.0 * iqr / (n ** (1.0 / 3.0)) if iqr > 0 else 0.0
    if bw <= 0:
        return int(math.sqrt(n))
    span = float(x.max() - x.min())
    nb = int(math.ceil(span / bw)) if span > 0 else int(math.sqrt(n))
    return max(2, min(nb, max(2, n // 2)))


def _as1d(x):
    x = np.asarray(x, float)
    if x.ndim > 1:
        x = x.ravel()
    return x[np.isfinite(x)]


# ======================================================================
# 1. 时延重构
# ======================================================================
def embed(x, m, tau=1):
    """时延重构 -> (L, m)，L = N - (m-1)·tau

    标准时间延迟重构：第 i 个向量 = (x[i], x[i+τ], …, x[i+(m-1)τ])，
    **起始下标 i 连续（步长 1）**，每个向量内部按 τ 抽点。
    返回空数组 (0, m) 表示样本不够。
    """
    x = np.asarray(x, float)
    m = int(m)
    tau = max(1, int(tau))
    if m < 1 or x.size < m:
        return np.zeros((0, m))
    L = x.size - (m - 1) * tau
    if L < 1:
        return np.zeros((0, m))
    idx = np.arange(m) * tau                 # [0, τ, 2τ, …, (m-1)τ]
    starts = np.arange(L)
    out = x[np.add.outer(starts, idx)]        # (L, m)，连续起始、内部按 τ 抽点
    return np.ascontiguousarray(out)


# ======================================================================
# 2. 互信息选 τ
# ======================================================================
def mutual_info(x, max_lag=20, n_bins=None):
    """互信息曲线 MI(τ), τ = 1..max_lag（二维直方图法，自然对数）

    首个**局部极小**（不是全局最小）对应最优时延；返回 ndarray 长度 max_lag。
    """
    x = _as1d(x)
    max_lag = max(1, int(max_lag))
    if n_bins is None:
        n_bins = max(4, int(round(math.sqrt(x.size))))
    n_bins = max(4, int(n_bins))
    out = np.empty(max_lag, dtype=float)
    for k in range(1, max_lag + 1):
        a = x[:-k]
        b = x[k:]
        if a.size < 8:
            out[k - 1] = 0.0
            continue
        pa, _ = np.histogram(a, bins=n_bins)
        pb, _ = np.histogram(b, bins=n_bins)
        pj, _, _ = np.histogram2d(a, b, bins=n_bins)
        pa = pa[pa > 0].sum()
        pb = pb[pb > 0].sum()
        pj = pj[pj > 0]
        # 用概率（除以各自总数）算熵，避免样本数差带来偏
        ha = -np.sum((pa / a.size) * np.log(pa / a.size)) if pa > 0 else 0.0
        hb = -np.sum((pb / b.size) * np.log(pb / b.size)) if pb > 0 else 0.0
        pj = pj / pj.sum()
        hj = -np.sum(pj * np.log(pj))
        out[k - 1] = max(0.0, ha + hb - hj)
    return out


def _first_local_min(curve):
    """返回曲线第一个局部极小处的下标；单调下降取 1，否则回退 1"""
    c = np.asarray(curve, float)
    if c.size <= 2:
        return 1
    for i in range(1, c.size - 1):
        if c[i] < c[i - 1] and c[i] <= c[i + 1]:
            return i + 1          # 下标 0 对应 τ=1
    # 没有局部极小：取第一个极小值点（非 0）
    if c[1] < c[0]:
        return 1
    return 1


# ======================================================================
# 3. 假近邻法选 m
# ======================================================================
def false_nearest_neighbors(x, tau=1, m_max=10, rtol=15.0, atol=2.0):
    """Kennel 假近邻比率（分 m=1..m_max 返回 dict）

    对 m 维嵌入的每个点找**最近邻 j***（排除 Theiler 窗 |i−j|≤1，即
    排除自身与紧邻的时间相关点），再比较 m+1 维距离

        d_{m+1} = sqrt(d_m² + (x_{j+mτ} − x_{i+mτ})²)   （j 即最近邻下标）

    判据（Kennel 1992 双准则）：
      - (d_{m+1} − d_m)/d_m > rtol，或
      - d_{m+1} > atol·σ(x)
    即计为假近邻。返回 {m: frac}；frac 首次 < 0.05 的 m 即可停。
    仅作嵌入维启发式，不进硬基准。
    """
    x = _as1d(x)
    tau = max(1, int(tau))
    m_max = max(2, int(m_max))
    out = {}
    std = x.std()
    for m in range(1, m_max + 1):
        A = embed(x, m, tau)          # (L1, m)
        B = embed(x, m + 1, tau)      # (L2, m+1)，B[:, :m] 与 A 逐行相同
        K = min(A.shape[0], B.shape[0])
        if K < 5 or std <= 0:
            out[m] = 1.0
            continue
        A = A[:K]
        B = B[:K]
        d_m, j = _nn_pairs(A, theiler=1)      # m 维最近邻距离与下标
        # m+1 维距离只多出"第 m+1 个坐标在邻居处的差值"这一项
        d_p = np.sqrt(d_m ** 2 + (B[:, -1] - B[j, -1]) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(d_m > 0, (d_p - d_m) / d_m, np.inf)
        crit2 = d_p / (std * atol)
        out[m] = float(np.mean((ratio > rtol) | (crit2 > 1.0)))
    return out


def _nn_pairs(A, theiler=1, max_work=4e6):
    """每行最近邻(排除 Theiler 窗 |i−j|≤theiler)的欧氏距离与下标

    分块 numpy 实现，临时内存按 max_work 个元素封顶（约 32 MB），
    对 L=5000、m≤10 也不会 OOM。返回 (dist, idx)，形状 (L,)。
    """
    L, m = A.shape
    idx = np.zeros(L, dtype=np.int64)
    dist = np.full(L, np.inf)
    chunk = max(1, int(max_work // max(1, L * m)))
    cols = np.arange(L)
    for a in range(0, L, chunk):
        blk = A[a:a + chunk]
        c = blk.shape[0]
        D = np.sqrt(((blk[:, None, :] - A[None, :, :]) ** 2).sum(axis=2))
        rows = np.arange(a, a + c)[:, None]
        D[np.abs(rows - cols[None, :]) <= theiler] = np.inf
        j = np.argmin(D, axis=1)
        idx[a:a + c] = j
        dist[a:a + c] = D[np.arange(c), j]
    return dist, idx


def auto_embed(x, max_lag=20, m_max=10, n_bins=None):
    """组合封装：MI 首个局部极小 -> τ；FNN 首次 < 0.05 -> m

    返回 (tau, m)。样本太短时回退 (1, 2) 不报错。
    """
    x = _as1d(x)
    if x.size < 16:
        return 1, 2
    mi = mutual_info(x, max_lag, n_bins)
    tau = _first_local_min(mi)
    fnn = false_nearest_neighbors(x, tau, m_max)
    m = m_max
    for k in range(1, m_max + 1):
        if fnn.get(k, 1.0) < 0.05:
            m = k
            break
    return int(tau), int(m)


# ======================================================================
# 4. 信息论族
# ======================================================================
def shannon_entropy(x, n_bins=None, normalize=True):
    """标量序列的 Shannon 熵（连续量按直方图近似）

    normalize=True 时除以 log(n_bins) 落在 [0,1]；n_bins 缺省用 Freedman–Diaconis。
    """
    x = _as1d(x)
    if x.size < 2:
        return float("nan")
    if n_bins is None:
        n_bins = _fd_bins(x)
    n_bins = max(2, int(n_bins))
    cnt, _ = np.histogram(x, bins=n_bins)
    p = cnt[cnt > 0].astype(float)
    if p.size == 0:
        return float("nan")
    p /= p.sum()
    H = -float(np.sum(p * np.log(p)))
    if normalize:
        H /= math.log(n_bins)
    return H


def ordinal_patterns(x, m, tau=1):
    """Bandt–Pompe 序模式计数

    对每条嵌入窗口取稳定排序（argsort kind='stable'，**天然处理相等值**），
    用 Lehmer 码映射成 [0, m!-1] 的整数；返回 (counts, m!)。
    """
    W = embed(x, m, tau)
    D = math.factorial(m)
    if W.shape[0] == 0:
        return np.zeros(D, dtype=int), D
    order = np.argsort(W, axis=1, kind="stable")     # (L, m) 每个窗口的排序
    L = order.shape[0]
    code = np.zeros(L, dtype=np.int64)
    for j in range(m):                                # 逐位累加 Lehmer 码
        later = order[:, j + 1:] if j + 1 < m else order[:, j + 1:j + 1]
        cnt = np.sum(later < order[:, j:j + 1], axis=1)
        code += cnt * math.factorial(m - 1 - j)
    counts = np.bincount(code.astype(int), minlength=D)
    return counts.astype(int), D


def permutation_entropy(x, m, tau=1, normalize=True):
    """排列熵 PE（Bandt–Pompe）

    归一化因子是 ln(m!)，不是 ln(N)。**N < 5·m! 返回 nan**（样本不足，
    否则静默得到系统性下偏值）。
    """
    x = _as1d(x)
    m = int(m)
    D = math.factorial(m)
    if x.size < 5 * D:
        return float("nan")
    counts, _ = ordinal_patterns(x, m, tau)
    N = counts.sum()
    p = counts[counts > 0].astype(float) / N
    H = -float(np.sum(p * np.log(p)))
    if normalize:
        H /= math.log(D)
    return H


def _cheb_within_count(W, r):
    """Chebyshev 距离下"距离 < r 的配对(含自)数"，numpy 逐行避免 scipy 依赖

    逐行与全体比对：每行只产生 (L, m) 的临时数组，内存 O(L·m) 而非 O(L²·m)，
    对 L=5000、m≤5 也只占几百 KB，不会触发 OOM。
    """
    L = W.shape[0]
    r = float(r)
    cnt = 0
    for i in range(L):
        d = np.max(np.abs(W[i] - W), axis=1)   # (L,)
        cnt += int(np.sum(d < r))
    return cnt


_SAMPEN_MAXN = 5000   # SampEn/ApEn 是 O(N²)：超过则均匀下采样，混沌轨道下采样对熵估计无碍


def _cap_rows(W, maxn=_SAMPEN_MAXN):
    if W.shape[0] <= maxn:
        return W
    idx = np.linspace(0, W.shape[0] - 1, maxn).round().astype(int)
    return W[idx]


def _cap_series(x, maxn):
    """序列过长时均匀抽样到 ≤ maxn 点（O(N²) 距离计算的防爆闸）"""
    x = np.asarray(x, float)
    if x.size <= maxn:
        return x
    idx = np.unique(np.linspace(0, x.size - 1, int(maxn)).round().astype(int))
    return x[idx]


def _pearson(a, b):
    """Pearson 相关系数（任一序列方差为 0 时返回 0.0，不报错）"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    va, vb = float(a.var()), float(b.var())
    if va <= 0.0 or vb <= 0.0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / np.sqrt(va * vb))


def _autocorr(d, max_lag):
    """归一化自相关 R(0..max_lag)（FFT，O(N log N)；d 已去均值）"""
    N = d.size
    denom = float(np.dot(d, d))
    if denom <= 0:
        return np.zeros(min(max_lag, N - 1) + 1)
    ac = np.fft.irfft(np.abs(np.fft.rfft(d, 2 * N)) ** 2)[:max_lag + 1]
    return ac / denom


def _corr_time(x, max_lag=None):
    """自相关时间: 归一化自相关首次落到 1/e 以下的滞后（样本数）

    白噪声 -> 1；光滑周期信号 -> T/4；过采样混沌 ODE -> 相关时间。
    用于 0-1 检验与关联维的**自动降采样 / 自动选 τ**（二者都要求采样
    间隔与相关时间相称：过采样会压制游走增长，欠采样会增厚点云）。
    """
    x = np.asarray(x, float)
    N = x.size
    if max_lag is None:
        max_lag = min(N // 4, 4000)
    max_lag = max(1, min(int(max_lag), N - 1))
    d = x - x.mean()
    R = _autocorr(d, max_lag)
    for lag in range(1, R.size):
        if R[lag] < 1.0 / math.e:
            return lag
    return max_lag


def _resample_stride(x, n_keep, tau_c=None, frac=1.0):
    """按相关时间降采样的 stride：使新采样间隔 ≈ frac·τ_c, 且保留 ≥ n_keep 点

    - τ_c 大（过采样 ODE）-> stride ≈ frac·τ_c，同时被 N//n_keep 封顶；
    - τ_c ≤ 2（映射 / 快混合）-> stride = 1，取**连续前段**：映射绝不可
      stride≥2 二次抽样（等于改看 T^stride 动力系统，点云增厚、标度区
      被吞——实测 Hénon stride2 的 D(6) 由 1.22 劣化到 1.5+）；
    - frac 由调用方给：0-1 检验要压到相关时间的 1/3（游走增长才起得来），
      关联维取 1.0（欠采样会增厚点云，过采样由小分位窗口抑制）。
    """
    N = x.size
    if N <= n_keep:
        return 1
    if tau_c is None:
        tau_c = _corr_time(x)
    if tau_c <= 2:
        return 1
    stride = max(1, int(round(frac * tau_c)))
    return max(1, min(stride, N // n_keep))


def _is_periodic(x, max_lag=None):
    """自相关持续振荡不衰减 -> 周期/准周期信号（0-1 检验不需降采样）

    周期信号的 p_c 游走本就该有界（K→0），降采样只会引入混叠风险
    （ relaxation 振荡的高次谐波在粗采样下混叠成假复杂，实测 VdP
    stride 60~80 时 K 被抬到 0.13~0.34）。判据：自相关末段包络
    仍保持全程包络的 30% 以上。
    """
    x = np.asarray(x, float)
    N = x.size
    if max_lag is None:
        max_lag = min(N // 2, 4000)
    max_lag = max(4, min(int(max_lag), N - 1))
    R = _autocorr(x - x.mean(), max_lag)
    tail = R[int(R.size * 0.75):]
    if tail.size < 2:
        return False
    amp_tail = float(np.max(np.abs(tail)))
    amp_all = float(np.max(np.abs(R)))
    return bool(amp_tail > 0.3 * amp_all and amp_all > 0.3)


def sample_entropy(x, m, r, metric="chebyshev"):
    """样本熵 SampEn（m 维模板 -> m+1 维模板的自匹配率）

    r **必须是绝对值**（默认由调用方传 0.2·σ）；Chebyshev 范数（文献通用）。
    A 或 B 为 0 时返回 nan（样本太短或未命中），不返回 inf。
    """
    x = _as1d(x)
    m = int(m)
    if r is None or r <= 0:
        r = 0.2 * x.std()
    r = float(r)
    Wm = _cap_rows(embed(x, m, 1))
    Wp = _cap_rows(embed(x, m + 1, 1))
    if metric == "chebyshev":
        B = _cheb_within_count(Wm, r)
        A = _cheb_within_count(Wp, r)
    else:
        from scipy.spatial.distance import cdist
        B = int(np.sum(cdist(Wm, Wm, metric=metric) < r))
        A = int(np.sum(cdist(Wp, Wp, metric=metric) < r))
    if B <= 1 or A <= 0:
        return float("nan")
    return -math.log(A / (B - (1 if metric == "chebyshev" else 0)))


def approx_entropy(x, m, r, metric="chebyshev"):
    """近似熵 ApEn（含自匹配；与 SampEn 对照：自匹配 vs 不自匹配）"""
    x = _as1d(x)
    m = int(m)
    if r is None or r <= 0:
        r = 0.2 * x.std()
    r = float(r)
    Wm = _cap_rows(embed(x, m, 1))
    Wp = _cap_rows(embed(x, m + 1, 1))
    if metric == "chebyshev":
        def phi(W):
            L = W.shape[0]
            if L == 0:
                return 0.0
            c = _cheb_within_count(W, r)
            C = c / L
            return math.log(C) if C > _EPS else math.log(_EPS)
    else:
        from scipy.spatial.distance import cdist
        def phi(W):
            L = W.shape[0]
            if L == 0:
                return 0.0
            D = cdist(W, W, metric=metric)
            C = np.mean(np.sum(D <= r, axis=1) / L)
            return math.log(C) if C > _EPS else math.log(_EPS)
    return phi(Wm) - phi(Wp)


def statistical_complexity(x, m, tau=1):
    """Rosso 等 (2007) 的 Jensen–Shannon 统计复杂度 C_JS = Q_JS · H_S[P]

    概率分布取 **排列序模式分布 P_π**（与 PE 同源，C-H 平面坐标自洽）。
    Q_0 公式里的 N 是支撑大小 m!（**不是序列长度 N**）：

        Q_0 = -2 · [ ((N+1)/N)·ln(N+1) - 2·ln(2N) + ln N ]^{-1}

    返回 dict(H, H_norm, Q, C, m, D)。样本不足返回全 nan。
    """
    x = _as1d(x)
    m = int(m)
    D = math.factorial(m)
    if x.size < 5 * D:
        return {"H": float("nan"), "H_norm": float("nan"), "Q": float("nan"),
                "C": float("nan"), "m": m, "D": D}
    counts, _ = ordinal_patterns(x, m, tau)
    N = counts.sum()
    p = counts.astype(float) / N
    H_S = -float(np.sum(p[p > 0] * np.log(p[p > 0])))          # 自然对数，未归一
    pe_uniform = math.log(D)
    Pmid = 0.5 * (p + 1.0 / D)
    H_mid = -float(np.sum(Pmid[Pmid > 0] * np.log(Pmid[Pmid > 0])))
    S = H_mid - 0.5 * (H_S + pe_uniform)                        # JS 散度(nats)
    denom = ((D + 1.0) / D) * math.log((D + 1.0) / D) - 2.0 * math.log(2.0 * D) + math.log(D)
    Q0 = -2.0 / denom
    Q_JS = Q0 * S
    C = Q_JS * H_S
    return {"H": H_S, "H_norm": H_S / pe_uniform, "Q": Q_JS,
            "C": C, "m": m, "D": D}


def lz_complexity(x, threshold="median"):
    """LZ76 字典复杂度（二值化序列，中位数阈值最稳健）

    返回 dict(c, c_norm)。c_norm = c·log2(n)/n 落在 (0, ~1.2]，
    白噪声→≈1，周期/常数→很小。c_norm 作为"复杂度指标"入 C-H 平面与报告。

    实现：标准贪婪 LZ78 解析（每遇到未出现过的子串就计一个短语）。
    对随机二值序列，短语数 c ~ n/log2(n)，故 c_norm → 1；
    周期序列短语重复率高，c_norm 远小于 1。
    """
    x = _as1d(x)
    if x.size < 2:
        return {"c": float("nan"), "c_norm": float("nan")}
    if threshold == "median":
        th = float(np.median(x))
    else:
        th = float(threshold)
    bits = "".join("1" if v > th else "0" for v in x)
    n = len(bits)
    if n == 0:
        return {"c": float("nan"), "c_norm": float("nan")}
    dic = set()
    w = ""
    c = 0
    for ch in bits:
        w = w + ch
        if w not in dic:
            dic.add(w)
            c += 1
            w = ""
    if w:                       # 末尾未闭合的子串也算一个短语
        c += 1
    c_norm = (c * math.log2(n)) / n if n > 1 else 0.0
    return {"c": c, "c_norm": c_norm}


# ======================================================================
# 5. 拓扑熵专线：Poincaré -> 符号动力学 -> 转移矩阵 -> ln ρ(T)
# ======================================================================
def symbolize_poincare(pts, axis=0, n_part=2):
    """庞加莱返回序列按某坐标等分区间 -> 符号序列 (int, 0..n_part-1)

    pts 可为 1D（返回映射值）或 (n, dim)（取第 axis 列）。等分 [min,max]；
    区间数为 0 或单点返回空/全 0。
    """
    v = np.asarray(pts, float)
    if v.ndim > 1:
        v = v[:, axis]
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.zeros(0, dtype=int)
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return np.zeros(v.size - 1, dtype=int)
    edges = np.linspace(lo, hi, n_part + 1)
    sym = np.digitize(v, edges[1:-1])        # 0..n_part-1
    return sym.astype(int)


def transition_matrix(sym, n_part, order=1):
    """行随机马尔可夫转移矩阵 (n_part × n_part)，order=1 相邻转移

    行归一化；未出现的符号保留零行。本矩阵用于度量熵/可视化；
    **拓扑熵请改用 `topological_entropy`**（它对二值邻接取谱半径）。
    """
    sym = np.asarray(sym, int)
    T = np.zeros((n_part, n_part), dtype=float)
    if sym.size < 2:
        return T
    # order=1：symbol[k] -> symbol[k+1]
    np.add.at(T, (sym[:-1], sym[1:]), 1.0)
    rs = T.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return T / rs


def topological_entropy(T):
    """h_top = ln(ρ(A))，ρ 为**二值邻接矩阵** A=(T>0) 的谱半径

    ⚠ 不能对**行归一化**的转移矩阵取谱半径 —— 随机矩阵谱半径恒为 1，
    会得到 h_top≡0。这里先二值化（"该转移是否出现过"），再取最大模特征值。
    对满 2-shift，A=全1(2×2)，ρ=2，h_top=ln2（与 logistic r=4 / 帐篷映射一致）。
    """
    T = np.asarray(T, float)
    if T.size == 0:
        return float("-inf")
    A = (T > 0).astype(float)
    e = np.linalg.eigvals(A)
    rho = float(np.max(np.abs(e)))
    if rho <= 0:
        return float("-inf")
    return math.log(rho)


# ======================================================================
# 6. 编排与报告
# ======================================================================
_METRIC_FUNCS = {
    "shannon": "shannon_entropy",
    "pe": "permutation_entropy",
    "sampen": "sample_entropy",
    "apen": "approx_entropy",
    "cjs": "statistical_complexity",
    "lz": "lz_complexity",
}


def complexity_profile(x, m=3, tau=1, r=None,
                       metrics=("shannon", "pe", "sampen", "apen", "cjs", "lz"),
                       auto=False, max_lag=20, m_max=10):
    """一次性算全部选中指标 -> dict（含嵌入参数与数据点数、耗时）

    参数
    ----
    x        : 1D 标量时间序列（某变量 x(t) 或庞加莱返回映射）
    m, tau   : 嵌入维 / 时延；auto=True 时用 auto_embed 覆盖（仅当未显给 tau/m）
    r        : SampEn/ApEn 容差绝对值；None -> 0.2·σ(x)
    metrics  : 指标关键字元组
    """
    import time
    x = _as1d(x)
    t0 = time.perf_counter()
    res = {"n": int(x.size), "m": int(m), "tau": int(tau), "r": r,
           "auto": bool(auto)}
    if auto and (tau is None or tau == 1) and m is None:
        tau_a, m_a = auto_embed(x, max_lag, m_max)
        res["tau"], res["m"] = int(tau_a), int(m_a)
    rr = r if r is not None and r > 0 else (0.2 * x.std())
    res["r_eff"] = float(rr)
    for key in metrics:
        if key == "shannon":
            res["shannon"] = shannon_entropy(x)
        elif key == "pe":
            res["pe"] = permutation_entropy(x, res["m"], res["tau"])
        elif key == "sampen":
            res["sampen"] = sample_entropy(x, res["m"], rr)
        elif key == "apen":
            res["apen"] = approx_entropy(x, res["m"], rr)
        elif key == "cjs":
            c = statistical_complexity(x, res["m"], res["tau"])
            res["cjs_C"] = c["C"]
            res["cjs_H"] = c["H_norm"]
            res["cjs_Q"] = c["Q"]
        elif key == "lz":
            lz = lz_complexity(x)
            res["lz"] = lz["c_norm"]
        elif key == "01":
            t1 = test_01(x)
            res["k01"] = t1["K"]
            res["k01_verdict"] = t1["verdict"]
        elif key == "cdim":
            cd = correlation_dimension(x, tau=res["tau"])
            res["cdim"] = cd["D2"]
            res["cdim_m"] = cd["m_used"]
        elif key == "surr":
            if x.size >= 200:
                sq = surrogate_test(x)
                res["surr_stat"] = sq["stat"]
                res["surr_p"] = sq["p"]
                res["surr_reject"] = sq["reject"]
    res["elapsed"] = time.perf_counter() - t0
    return res


def scan_complexity(series_factory, pvals, metric="pe", m=3, tau=1, r=None,
                    **kw):
    """指标随参数扫描：series_factory(p) -> 1D 数组，逐 p 算 metric

    返回 (pvals, vals, ns)。dynsys 各版的 GUI 提供 series_factory
    （内部用本版 engine 重积分），complexity 模块本身不依赖 engine。
    """
    pvals = np.asarray(pvals, float)
    ys = np.empty(pvals.shape, dtype=float)
    ns = np.empty(pvals.shape, dtype=int)
    for i, p in enumerate(pvals):
        x = _as1d(series_factory(p))
        ns[i] = x.size
        if metric == "pe":
            ys[i] = permutation_entropy(x, m, tau)
        elif metric == "shannon":
            ys[i] = shannon_entropy(x)
        elif metric == "sampen":
            ys[i] = sample_entropy(x, m, r or 0.2 * x.std())
        elif metric == "apen":
            ys[i] = approx_entropy(x, m, r or 0.2 * x.std())
        elif metric == "cjs":
            ys[i] = statistical_complexity(x, m, tau)["C"]
        elif metric == "lz":
            ys[i] = lz_complexity(x)["c_norm"]
        elif metric == "01":
            ys[i] = test_01(x)["K"]
        elif metric == "cdim":
            ys[i] = correlation_dimension(x, m_max=max(2, m),
                                          tau=tau)["D2"]
        else:
            ys[i] = float("nan")
    return pvals, ys, ns


def format_complexity_report(res, cfg=None):
    """把 complexity_profile 的结果排版成中文报告文本"""
    cfg = cfg or {}
    lines = []
    src = cfg.get("source", "时间序列")
    lines.append(f"数据源: {src}   点数 N = {res.get('n','?')}")
    lines.append(f"嵌入: m = {res.get('m')}   τ = {res.get('tau')}"
                 + (f"   r = {res.get('r_eff'):.4g}" if res.get('r_eff') else ""))
    if cfg.get("auto"):
        lines.append("（嵌入参数由互信息+假近邻法自动选取）")
    lines.append("-" * 52)
    def fmt(v, nd=4):
        if v is None:
            return "  —"
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return "  nan（样本不足）"
        return f"  {v:.{nd}g}"
    if "shannon" in res:
        lines.append(f"Shannon 熵 H (归一化)      : {fmt(res['shannon'])}")
    if "pe" in res:
        lines.append(f"排列熵 PE (归一化)        : {fmt(res['pe'])}")
    if "sampen" in res:
        lines.append(f"样本熵 SampEn             : {fmt(res['sampen'])}")
    if "apen" in res:
        lines.append(f"近似熵 ApEn               : {fmt(res['apen'])}")
    if "cjs_C" in res:
        lines.append(f"统计复杂度 C_JS           : {fmt(res['cjs_C'])}")
        lines.append(f"  └ H_S(归一) / Q_JS       : "
                     f"{fmt(res.get('cjs_H'))} / {fmt(res.get('cjs_Q'))}")
    if "lz" in res:
        lines.append(f"LZ 复杂度 (归一化)        : {fmt(res['lz'])}")
    if "h_top" in res:
        lines.append(f"拓扑熵 h_top = ln ρ(T)    : {fmt(res['h_top'])}")
        lines.append(f"  └ 分区数 n_part = {res.get('n_part')}  符号数 = {res.get('n_sym')}")
    if "k01" in res:
        lines.append(f"0-1 检验 K                 : {fmt(res['k01'])}"
                     f"   [{res.get('k01_verdict', '')}]")
    if "cdim" in res:
        lines.append(f"关联维 D₂                  : {fmt(res['cdim'])}"
                     f"   (m_used = {res.get('cdim_m', '?')})")
    if "surr_stat" in res:
        lines.append(f"替代检验 统计量/p           : "
                     f"{fmt(res['surr_stat'])} / {fmt(res['surr_p'])}"
                     f"   {'拒绝零假设' if res.get('surr_reject') else '不拒绝'}")
    lines.append("-" * 52)
    lines.append(f"计算耗时: {res.get('elapsed', 0):.3f} s"
                 + ("   (numba 加速)" if cfg.get("numba") else ""))
    return "\n".join(lines)


# ======================================================================
# 6.5 B8 · 混沌量化三指标（0-1 检验 / 关联维 / 替代数据）
#
# 三者的分工（重要，GUI 报告与帮助文件同此口径）：
#   0-1 检验      K→1 = "非规则"（混沌**与噪声都**使 K→1，二者不可分）；
#                 K→0 = 规则（周期/准周期）。
#   IAAFT 替代    检验"静态线性/高斯"零假设：拒绝 → 存在确定性非线性结构；
#                 不拒绝 → 与线性相关随机过程无法区分（正弦、白噪声均不拒绝）。
#   关联维 D₂     分数维值支持确定性奇怪吸引子；白噪声 D₂→嵌入维（无饱和）。
# 判读组合：K→1 且替代检验拒绝 → 混沌；K→0 → 规则；K→1 但不拒绝 → 随机。
# ======================================================================
def test_01(x, n_cut_frac=0.1, n_c=100, seed=0):
    """Gottwald–Melbourne 0-1 混沌检验

    原理（Gottwald & Melbourne 2004, Proc. R. Soc. A 460:1943；
    相关法实现规范见 2009, SIAM J. Appl. Dyn. Syst. 8:129）
    -------------------------------------------------------
    对标量序列 {x_j} 取 φ_j = x_j²，对每个随机频率 c ∈ (0, π) 构造

        p_c(n) = Σ_{j=0}^{n} φ_j·cos[(j+1)c]
        q_c(n) = Σ_{j=0}^{n} φ_j·sin[(j+1)c]

    均方位移（n = 0..ncut,  ncut ≈ (N−1)/10）

        M_c(n) = 1/(N−1)·Σ_j { [p_c(j+n)−p_c(j)]² + [q_c(j+n)−q_c(j)]² }

    相关法判据 K_c = corr(ξ, Δ)，其中 ξ = (0,1,…,ncut)、
    Δ = (M_c(0),…,M_c(ncut))。规则系统 M_c(n) 有界振荡 → K_c → 0；
    混沌系统 M_c(n) 随 n 线性增长（相位相干）→ K_c → 1。
    对 n_c 个随机 c 取**中位数** K。

    ⚠ 已知局限：**噪声同样使 K→1**（iid 白噪声的 p_c 是随机游走，
    均方位移同样线性增长）。故 K→1 只说明"非规则"，区分混沌与噪声
    必须配合 IAAFT 替代数据检验（见 surrogate_test）。

    返回 dict(K, verdict, c_list, N, K_c, M_med, ns, ncut, n)。
    N < 60 或 ncut < 3 返回 nan + "样本不足"。

    采样率处理（实测标定，重要）：GM 检验隐含"采样间隔与动力系统
    相关时间相称"。对**过采样**数据（ODE 小步长积分），p_c 的随机
    游走增量被光滑性/反相关抵消，M_c(n) 不再线性增长 → K 被压到 0
    （Lorenz dt=0.005 全序列实测 K=−0.09）。本函数按自相关时间自动
    降采样（stride ≈ τ_c/3，保底 200 点）后再检验：Lorenz 实测
    K=0.98~0.99。周期/准周期信号不降采样（游走本就该有界，降采样
    只会混叠抬 K）。
    """
    y = _as1d(x)
    stride = 1 if _is_periodic(y) else _resample_stride(y, 200, frac=1.0 / 3.0)
    if stride > 1:
        y = y[::stride]
    N = y.size
    ncut = int(round((N - 1) * float(n_cut_frac)))
    ncut = int(max(3, min(ncut, N - 2)))
    if N < 60 or ncut < 3:
        return {"K": float("nan"), "verdict": "样本不足 (N<60)",
                "c_list": [], "N": int(N), "K_c": np.zeros(0),
                "M_med": np.zeros(0), "ns": np.zeros(0, dtype=int),
                "ncut": 0, "n": int(N)}
    phi = y * y
    rng = np.random.default_rng(seed)
    n_c = max(1, int(n_c))
    xi = np.arange(ncut + 1, dtype=float)
    Kc = np.empty(n_c)
    Mall = np.empty((n_c, ncut + 1))
    for i in range(n_c):
        c = float(rng.uniform(0.0, np.pi))
        M = _msd_curve(phi, c, ncut)
        Mall[i] = M
        Kc[i] = _pearson(xi, M)
    K = float(np.median(Kc))
    M_med = np.median(Mall, axis=0)
    if K > 0.6:
        verdict = "混沌或随机 (K→1)"
    elif K > 0.3:
        verdict = "临界/过渡 (K 居中)"
    else:
        verdict = "规则/周期 (K→0)"
    return {"K": K, "verdict": verdict,
            "c_list": f"{n_c} 个随机 c∈(0,π), 取 K_c 中位数",
            "N": int(N), "K_c": Kc, "M_med": M_med,
            "ns": xi.astype(int), "ncut": ncut, "n": int(N),
            "n_orig": int(_as1d(x).size), "stride": int(stride)}


def _msd_curve(phi, c, ncut):
    """GM 0-1 检验：单个频率 c 的均方位移曲线 M_c(n), n = 0..ncut

    p_c(m) = Σ_{j≤m} φ_j·cos[(j+1)c]（cumsum，m = 0..N-1），q_c 为 sin 版。
    用**精确自相关恒等式**替代 O(N·ncut) 双重循环（复杂度 O(N log N)）：

        Σ_{j=0}^{N-n-1} [P(j+n) − P(j)]² = S + Suf(n) − Pre(n) − 2·SP(n)

    其中 SP(n) = Σ_j P(j+n)P(j)（lag-n 自相关，rfft 零填充到 2N 求，
    无循环缠绕），Pre(n) = Σ_{m<n} P(m)²，Suf(n) = Σ_{m≤N-n-1} P(m)²，
    S = Σ_all P(m)²。数值上 T(n) 与 S 同阶时相消不严重（小 n 时相对
    误差 ~ eps·N/n，n=1、N=1e5 仍余 ~10 位有效数字）。
    """
    N = phi.size
    j = np.arange(1, N + 1)
    ang = j * c
    P = np.cumsum(phi * np.cos(ang))
    Q = np.cumsum(phi * np.sin(ang))

    def _T(P):
        S = float(np.dot(P, P))
        c2 = np.cumsum(P * P)                       # c2[m] = Σ_{i≤m} P(i)²
        # SP(n) = Σ_{j=0}^{N-n-1} P(j+n)P(j),  n = 0..ncut
        SP = np.fft.irfft(np.abs(np.fft.rfft(P, 2 * N)) ** 2)[:ncut + 1]
        n = np.arange(ncut + 1)
        pre = np.concatenate(([0.0], c2[:-1]))[n]   # pre(n) = Σ_{m<n}
        suf = np.empty(ncut + 1)
        suf[0] = S
        suf[1:] = c2[N - 1 - n[1:]]                 # suf(n) = Σ_{m≤N-n-1}
        return S + suf - pre - 2.0 * SP

    M = (_T(P) + _T(Q)) / float(N - 1)
    M[0] = 0.0
    return np.maximum(M, 0.0)


def correlation_dimension(x, m_max=12, tau=None, n_r=16, n_max=3000,
                          p_lo=0.2, p_hi=3.0, max_pairs=200000, seed=0):
    """Grassberger–Procaccia 关联维 D₂（m 扫描 + 饱和判据）

    对 m = 1..m_max 延时嵌入，在标度区半径栅格上算关联积分

        C(r) = #{i<j : ‖X_i − X_j‖ < r} / (L(L−1)/2)

    （**只计 i<j**：含自配对会在小 r 端抬出 1/L 的噪声地板，压低斜率），
    D(m) = d log C / d log r 的线性拟合斜率。标度区取距离分布的
    [p_lo, p_hi] **小分位**之间（默认 [0.2%, 3%]）——实测标定：Hénon
    在 0.2%~3% 分位局部斜率稳定在 1.20~1.23，超过 ~5% 分位后曲率
    上行；大分位窗口会把 Lorenz 从 2.06 低估到 1.86。

    采样率处理（实测标定，重要）：
    - stride 按自相关时间自动降采样（保留 ≥ n_max 点，过采样 ODE 的
      时序相关由小分位窗口 + 降采样共同抑制）；τ 缺省取相关时间在新
      采样下的整数值。**映射不可 stride≥2 二次抽样**（等于改看 T^stride，
      点云增厚、标度区消失——实测 stride2 的 Hénon D(6) 由 1.22 劣化到
      1.5+），故 τ_c≈1 时 stride=1 取连续前段。
    - m 扫描带**饱和早停**：连续两个 |D(m)−D(m−1)| < 0.02 且跨度
      < 0.1 即停（吸引子典型 m=3~5 停，省 4/5 机时）；白噪声 D(m)≈m
      不停，扫到 m_max，其"无饱和"本身即随机签名。

    饱和判据：D̄ = 最后 3 个有效 D(m) 的中值；m_used = 最小满足
    |D(m) − D̄| ≤ max(0.1, 0.1·|D̄|) 的 m；D₂ = 最后 3 个 D(m) 的中值。

    参数
    ----
    m_max     : 嵌入维扫描上限（GUI 传入，默认 12）
    tau       : 时延；None -> 按相关时间自动选
    n_max     : 距离计算点数上限（O(L²) 防爆闸，默认 3000）
    p_lo/p_hi : 标度区（距离分布百分位），默认 [0.2%, 3%]

    返回 dict(D2, m_used, slopes{m}, C_vals{m}, r_vals, n, n_pts,
    stride, tau, tau_c, n_orig, scale_note)。
    """
    x0 = _as1d(x)
    n_orig = int(x0.size)
    tau_c = _corr_time(x0)
    stride = _resample_stride(x0, n_max, tau_c)
    x = x0[::stride][:n_max]
    if tau is None:
        tau = max(1, int(round(tau_c / max(1, stride))))
    tau = max(1, int(tau))
    m_max = max(2, int(m_max))
    n_r = max(8, int(n_r))
    n = int(x.size)
    std = float(x.std()) if n > 1 else 0.0
    blank = {"D2": float("nan"), "m_used": None, "r_vals": None,
             "C_vals": {}, "slopes": {}, "n": n, "n_pts": 0,
             "stride": int(stride), "tau": int(tau), "tau_c": int(tau_c),
             "n_orig": n_orig, "scale_note": "样本不足或常值序列"}
    if n < 200 or not math.isfinite(std) or std <= 0:
        return blank
    slopes, C_all = {}, {}
    L_used = 0
    prev = []
    for m in range(1, m_max + 1):
        W = embed(x, m, tau)                        # (L, m)
        L = W.shape[0]
        if L < 40:
            break
        L_used = L
        # ---- 标度区半径栅格：距离分布 [p_lo, p_hi] 小分位 ----
        d = _pair_dists(W, max_pairs, seed)
        if d.size < 50:
            slopes[m] = float("nan")
            continue
        r_lo, r_hi = (float(v) for v in np.percentile(d, [p_lo, p_hi]))
        if not (r_lo > 0 and r_hi > r_lo):
            slopes[m] = float("nan")
            continue
        r_vals = np.logspace(math.log10(r_lo), math.log10(r_hi), n_r)
        r2 = r_vals ** 2
        # ---- 精确计数：只计 i<j，分块 + searchsorted 一次成直方图 ----
        tot = L * (L - 1) / 2.0
        cnt = np.zeros(n_r)
        chunk = max(1, int(4e6 // max(1, L * m)))
        for a in range(0, L - 1, chunk):
            blk = W[a:a + chunk]
            c = blk.shape[0]
            D2 = ((blk[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
            rows = np.arange(a, a + c)[:, None]
            D2[rows >= np.arange(L)[None, :]] = np.inf      # 只保留 j > i
            h = np.bincount(
                np.searchsorted(r2, D2.ravel(), side="right"),
                minlength=n_r + 1)
            cnt += np.cumsum(h)[:n_r]
        C = cnt / tot
        C_all[m] = C
        good = C > 0
        if good.sum() < 4:
            slopes[m] = float("nan")
            continue
        lr, lC = np.log(r_vals[good]), np.log(C[good])
        A = np.vstack([lr, np.ones(int(good.sum()))]).T
        slopes[m] = float(np.linalg.lstsq(A, lC, rcond=None)[0][0])
        # ---- 饱和早停：连续两个 |Δ| < 0.02 且跨度 < 0.1 ----
        prev.append(slopes[m])
        if m >= 4 and len(prev) >= 3:
            d1, d2 = prev[-1] - prev[-2], prev[-2] - prev[-3]
            span = max(prev[-3:]) - min(prev[-3:])
            if abs(d1) < 0.02 and abs(d2) < 0.02 and span < 0.1:
                break
    valid = {m: s for m, s in slopes.items() if math.isfinite(s)}
    if not valid:
        blank["slopes"] = slopes
        blank["C_vals"] = C_all
        blank["n_pts"] = L_used
        blank["scale_note"] = "标度区无效 (距离分布退化)"
        return blank
    ms = sorted(valid)
    tail = [valid[m] for m in ms[-3:]]
    Dbar = float(np.median(tail))
    tol = max(0.1, 0.1 * abs(Dbar))
    cand = [m for m in ms if abs(valid[m] - Dbar) <= tol]
    m_used = int(cand[0]) if cand else int(ms[-1])
    return {"D2": float(np.median(tail)), "m_used": m_used,
            "r_vals": None, "C_vals": C_all, "slopes": slopes,
            "n": n, "n_pts": L_used, "stride": int(stride),
            "tau": int(tau), "tau_c": int(tau_c), "n_orig": n_orig,
            "scale_note": f"标度区=距离分布[{p_lo:g}%,{p_hi:g}%]分位, "
                          f"τ={tau}(相关时间{tau_c}), stride={stride}, "
                          f"m=1..{ms[-1]}, L={L_used}"}


def _pair_dists(X, max_pairs=200000, seed=0):
    """嵌入点云的距离样本（用于定标度区分位；超出上限按随机抽样）"""
    M = X.shape[0]
    n_pair = M * (M - 1) // 2
    if n_pair <= max_pairs:
        step = 1024
        ds = []
        for a in range(0, M - 1, step):
            d = np.linalg.norm(X[a + 1:] - X[a], axis=1)
            ds.append(d)
        return np.concatenate(ds)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, M, int(max_pairs))
    j = rng.integers(0, M, int(max_pairs))
    keep = i != j
    return np.linalg.norm(X[i[keep]] - X[j[keep]], axis=1)


def iaaft_surrogate(x, n_sur=19, n_iter=10, seed=None):
    """IAAFT（迭代振幅调整傅里叶变换）替代序列

    同时保持**功率谱（幅值）**与**振幅分布（排序匹配）**的零假设替代：
    随机相位化 + 原序列重排交替迭代 n_iter 次收敛。返回 (n_sur, N) 数组。

    用于非线性显著性检验：若原序列的某判别统计量落在 n_sur 条替代序列
    的分布之外，则拒绝"线性相关随机过程"零假设。注意零假设是**静态
    线性**，不拒绝不等于混沌（正弦、白噪声都不被拒绝）。
    """
    y = _as1d(x)
    N = y.size
    if N < 4 or n_sur < 1:
        return np.zeros((max(1, int(n_sur)), 0))
    rng = np.random.default_rng(seed)
    ref_sorted = np.sort(y)
    out = np.empty((int(n_sur), N))
    half = N // 2 + 1
    for s in range(int(n_sur)):
        z = y.copy()
        for _ in range(max(1, int(n_iter))):
            ph = rng.uniform(0.0, 2.0 * np.pi, half)
            ph[0] = 0.0
            if N % 2 == 0:
                ph[-1] = 0.0
            amp = np.abs(np.fft.rfft(z))
            z = np.fft.irfft(amp * np.exp(1j * ph), n=N)
            z = ref_sorted[np.argsort(np.argsort(z))]
        out[s] = z
    return out


def surrogate_test(x, n_surr=20, alpha=0.05, seed=0, statistic="pe",
                   m=3, tau=1):
    """替代数据零假设检验（IAAFT + 判别统计量显著性）

    statistic 可选：
      "pe"     — 排列熵 PE(m, τ)（默认，判别力最强，混沌 z≈−85）
      "c-dim"  — 关联维 D₂
      "01"     — 0-1 检验 K（可用：IAAFT 破坏相位相干，混沌 K→1 而
                 其替代 K 回落 -> 可拒绝；但 K 对白噪声也→1，故 01
                 单独无法区分"混沌"与"噪声"，需配合本检验或 PE）

    原序列与 n_surr 条 IAAFT 替代序列比较：

        z = (stat_orig − mean(surr)) / std(surr),   p = 2·(1−Φ(|z|))

    p < alpha -> 拒绝"由线性相关随机过程生成"的零假设
    （即存在静态非线性/确定性结构）。

    sd=0 的退化分支：当替代统计量方差为零（原序列与全部替代序列
    在数值精度内不可区分，典型如纯正弦/白噪声）时，若 |stat_orig
    − mean(surr)| ≤ 1e-12 判为"不可区分 -> 不拒绝 (p=1)"；否则判为
    极端偏离 (p=0)。**不会**因 sd=0 误触发 nan→reject。

    返回 dict(stat, statistic, surr_mean, surr_std, z, p, reject,
    verdict, n_surr)。
    """
    from math import erf, sqrt
    y = _as1d(x)

    def _stat(v):
        if statistic == "01":
            return test_01(v)["K"]
        if statistic == "c-dim":
            return correlation_dimension(v)["D2"]
        if statistic == "pe":
            return permutation_entropy(v, m, tau)
        raise ValueError(f"未知统计量: {statistic}")

    s0 = _stat(y)
    surr = iaaft_surrogate(y, n_sur=n_surr, seed=seed)
    ss = np.array([_stat(s) for s in surr], dtype=float)
    ss = ss[np.isfinite(ss)]
    if ss.size < 5 or not np.isfinite(s0):
        return {"stat": float(s0) if np.isfinite(s0) else float("nan"),
                "statistic": statistic,
                "surr_mean": float("nan"), "surr_std": float("nan"),
                "z": float("nan"), "p": float("nan"),
                "reject": None, "verdict": "样本不足", "n_surr": int(ss.size)}
    mu, sd = float(ss.mean()), float(ss.std())
    if sd > 0:
        z = (s0 - mu) / sd
        p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / sqrt(2.0))))
    elif abs(s0 - mu) <= 1e-12:
        # 原序列与全部替代序列在精度内不可区分 -> 不拒绝
        z, p = 0.0, 1.0
    else:
        # sd=0 但原序列明显偏离唯一取值 -> 极端拒绝
        z, p = float("inf"), 0.0
    reject = bool(p < alpha)
    verdict = (f"拒绝零假设 (p={p:.3g} < {alpha})" if reject
               else f"不拒绝零假设 (p={p:.3g} ≥ {alpha})")
    return {"stat": float(s0), "statistic": statistic,
            "surr_mean": mu, "surr_std": sd, "z": float(z), "p": float(p),
            "reject": reject, "verdict": verdict, "n_surr": int(ss.size)}


# ======================================================================
# 7. 绘图（惰性 import matplotlib，避免无 GUI 场景的 import 成本）
# ======================================================================
def plot_ch_plane(records, title="C-H complexity-entropy plane"):
    """C-H 平面：横轴归一化 PE，纵轴 C_JS。

    records: list of dict(pe_norm, C, label, category)
    category ∈ {'period','chaos','random'} 决定着色区域参考线。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dynanasys import plotting as _pl
    _pl.set_style(None)
    fig, ax = _pl.new_fig(_pl.FIG_INCH1, style=None)
    cats = {"period": "#2a7fff", "chaos": "#d11f1f", "random": "#1f9d55"}
    for rec in records:
        c = cats.get(rec.get("category", "chaos"), "#555")
        ax.scatter(rec["pe_norm"], rec["C"], s=42, color=c,
                   edgecolor="white", linewidth=0.6, zorder=3,
                   label=rec.get("label", ""))
        if rec.get("label"):
            ax.annotate(rec["label"], (rec["pe_norm"], rec["C"]),
                        textcoords="offset points", xytext=(5, 4),
                        fontsize=8, color="#333")
    ax.set_xlabel(r"Permutation entropy $H[P_\pi]$ (normalized)")
    ax.set_ylabel(r"Statistical complexity $C_{JS}$")
    ax.set_title(title, fontsize=_pl.FIG_TITLE_SIZE if hasattr(_pl, "FIG_TITLE_SIZE") else 11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    if records:
        ymax = max(r["C"] for r in records if not math.isnan(r.get("C", float("nan"))))
        ax.set_ylim(0, max(0.05, ymax * 1.15))
    # 理论界 Q0 曲线（C_JS ≤ Q0·H，H≤1）：画出上界参考抛物线
    hg = np.linspace(0, 1, 100)
    ax.plot(hg, hg * 0.45, "--", color="#999", lw=1,
            label=r"reference $\sim 0.45\,H$")
    ax.legend(fontsize=8, loc="upper left")
    return fig


def plot_metric_scan(pvals, vals, metric, pname="a", title=None):
    """指标-参数扫描曲线：横轴参数，纵轴指标值"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dynanasys import plotting as _pl
    _pl.set_style(None)
    fig, ax = _pl.new_fig(_pl.FIG_INCH1, style=None)
    ax.plot(pvals, vals, "-o", color="#d11f1f", ms=3, lw=1.2)
    ax.set_xlabel(rf"Parameter ${pname}$")
    ax.set_ylabel(metric)
    ax.set_title(title or rf"{metric} vs ${pname}$",
                 fontsize=_pl.FIG_TITLE_SIZE if hasattr(_pl, "FIG_TITLE_SIZE") else 11)
    ax.grid(True, alpha=0.3)
    return fig
