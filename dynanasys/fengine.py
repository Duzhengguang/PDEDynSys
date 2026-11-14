# -*- coding: utf-8 -*-
"""分数阶数值引擎: Caputo-PECE 积分 / α 分岔 / 分数阶稳定性 / α=1 的 LE 与截面

与第一代(整数阶)的分工
----------------------
* **α = 1**: 一切照旧。时序图、相图、庞加莱截面、Lyapunov 指数谱全部走
  第一代已验证的 RK4 + Benettin 代码(含 Numba 加速), 结果与原程序一致。
* **0 < α < 1**: 时序图 / 相平面 / 相轨线 / 平衡点 / 雅可比 / 特征多项式 /
  特征根 / α 分岔 由本模块提供; 其中只有**积分器**被替换成 Caputo PECE
  (右端与 Jacobian 完全复用第一代代码, 因为分数阶只改左端导数)。

积分器: 预测-校正 PECE (Caputo, 乘积积分 + 线性插值)
---------------------------------------------------
    yp = y₀ + Σ_j W_j f_j + b(1)·f_n                (预测: 末段 f 冻结)
    y  = y₀ + Σ_j W_j f_j + b(1)·f(t_{n+1}, yp)     (校正: 梯形)
    f_{n+1} = f(t_{n+1}, y)                          (再求值, 存入历史)

权重 W 由 fractional.pece_weight_table 给出, α=1 时精确退化为复合隐式梯形法。
采用"绝对形式"每步从 y₀ 重算(不做增量累加), 这是 Caputo 积分形式的要求。

性能
----
PECE 每步要用到全部历史, 单条轨道代价 O(n²·dim)。因此:
  * 单条轨迹默认上限 max_steps=20000 步, 超出自动放大步长并在报告中说明;
  * α 分岔按 α 值**批量**积分(不同 α 的权重不同, 但右端可一次向量化求值),
    代价 ~ N·dim·n², 请先用小步数试跑。
"""
from __future__ import annotations

import os
import numpy as np

from . import engine                      # 整数阶引擎(α=1 时复用)
from . import fractional as F

# 分岔扫描时"把 α 当扫描参数"的写法
ALPHA_KEYS = {"alpha", "α", "ALPHA", "__alpha__", "order", "阶数"}


def is_alpha_name(name):
    """扫描参数名是否指阶数 α"""
    return str(name or "").strip() in ALPHA_KEYS


def is_integer(system):
    """系统是否为整数阶(所有方程 α=1)"""
    return not getattr(system, "is_fractional", False)


def orders_of(system, alpha=None):
    """返回 (N, dim) 形式的阶数数组; alpha 给定时覆盖系统阶数"""
    dim = system.dim
    base = np.asarray(getattr(system, "orders", [1.0] * dim), dtype=float)
    if alpha is not None:
        base = np.full(dim, float(alpha))
    return np.broadcast_to(base, (1, dim)).copy()


# ======================================================================
# Caputo PECE 批量积分器
# ======================================================================
def pece_batch(rhs, y0, alphas, h, n_steps, token=None, on_step=None,
               progress_label="PECE", mem_len=0):
    """多系统(可各有不同阶数)同步做 Caputo PECE 积分

    Parameters
    ----------
    rhs : callable(t, Y) -> (N, dim)
        右端函数, 支持批量; t 为当前时刻。
    y0 : (N, dim)
        初值(各分量即 y₀, Caputo 的常数平移已含在其中)。
    alphas : (N,) 或 (N, dim)
        阶数。(N,) 表示同阶系统(每个系统一个 α); (N, dim) 表示每个方程
        可有各自的阶数(非同阶系统)。
    h : float   步长
    n_steps : int  步数
    on_step : callable(ns, Y_prev, Y_new) 可选, 每步结束回调(用于截面采样)

    Returns
    -------
    (n_steps+1, N, dim) 轨迹
    """
    Y0 = np.atleast_2d(np.asarray(y0, dtype=float))
    N, dim = Y0.shape
    av = np.asarray(alphas, dtype=float)
    if av.ndim == 1:
        av = np.broadcast_to(av[:, None], (N, dim))     # 同阶 -> (N, dim)
    if av.shape != (N, dim):
        raise ValueError(f"阶数形状 {av.shape} 与 (N,dim)=({N},{dim}) 不符")
    for a in np.unique(av):
        F.check_alpha(a)
    per_eq = bool(np.ptp(av) > 1e-12)      # 是否非同阶(需要逐分量权重)

    L = int(n_steps) + 3
    if per_eq:
        A_tab, B_tab = F.pece_weight_tables(av.ravel(), L - 1, h)
        A3 = A_tab.reshape(N, dim, L).transpose(0, 2, 1)     # (N, L, dim)
        B3 = B_tab.reshape(N, dim, L).transpose(0, 2, 1)
        tail = B3[:, 1, :]                                    # (N, dim)
    else:
        A2, B2 = F.pece_weight_tables(av[:, 0], L - 1, h)     # (N, L)
        A3, B3 = A2, B2
        tail = B2[:, 1][:, None]                              # (N, 1)

    Fh = np.empty((N, n_steps + 2, dim), dtype=float)          # f 历史
    Yout = np.empty((n_steps + 1, N, dim), dtype=float)
    Y = Y0.copy()
    Yout[0] = Y0
    Fh[:, 0, :] = np.asarray(rhs(0.0, Y), dtype=float)

    Wb_head = np.zeros((N, 1, dim)) if per_eq else np.zeros((N, 1))
    for ns in range(int(n_steps)):
        # 权重: 下标 j (0..ns) 对应 f_j, 系数 W[j] = a(ns+1-j) + b(ns+2-j)
        #   j = 0 只有 a 项(b 作用于 f_{j+1}, 故 b 的下标从 j=1 起)
        # 短记忆原理(mem_len>0): GL/PECE 核权重随步衰减, 仅对最近 L 步求和,
        #   每步 O(n) 降为 O(L)。注意 α<1 时截断尾差 O(L^{-α}) 会显著改变
        #   分岔定性结构, 故分岔入口默认不启用(见 alpha_bifurcation)。
        nsp1 = ns + 1
        mem = int(mem_len) if (mem_len and mem_len > 0) else 0
        if per_eq:
            Wa = A3[:, 1:ns + 2, :][:, ::-1, :]                # (N, ns+1, dim)
            Wb = np.concatenate(
                (Wb_head, B3[:, 2:ns + 2, :][:, ::-1, :]), axis=1)
            W = Wa + Wb
            if mem and nsp1 > mem:
                S = np.einsum("nld,nld->nd", W[:, -mem:, :],
                              Fh[:, nsp1 - mem:nsp1, :])
            else:
                S = np.einsum("nld,nld->nd", W, Fh[:, :nsp1, :])
        else:
            Wa = A2[:, 1:ns + 2][:, ::-1]                      # (N, ns+1)
            Wb = np.concatenate(
                (np.zeros((N, 1)), B2[:, 2:ns + 2][:, ::-1]), axis=1)
            W = Wa + Wb
            if mem and nsp1 > mem:
                S = np.matmul(W[:, None, -mem:],
                              Fh[:, nsp1 - mem:nsp1, :])[:, 0, :]
            else:
                S = np.matmul(W[:, None, :], Fh[:, :nsp1, :])[:, 0, :]

        fn = Fh[:, ns, :]
        yp = Y0 + S + tail * fn                                # 预测
        fn1p = np.asarray(rhs((ns + 1) * h, yp), dtype=float)  # 求值
        Ynew = Y0 + S + tail * fn1p                            # 校正
        if not np.all(np.isfinite(Ynew)):
            Ynew = np.where(np.isfinite(Ynew), Ynew, 0.0)
        Yout[ns + 1] = Ynew
        Fh[:, ns + 1, :] = np.asarray(rhs((ns + 1) * h, Ynew), dtype=float)
        Y = Ynew
        if on_step is not None:
            on_step(ns, Yout[ns], Ynew)
        if token is not None and ns % 200 == 0:
            token.check()
            token.report((ns + 1) / max(n_steps, 1), progress_label)

    return Yout


def pece_batch_final(rhs, y0, orders, h, n_steps, window_len=0,
                     window_stride=1, overflow_guard=1e30,
                     reset_on_fail=True, mem_cap_gb=2.0, token=None,
                     progress_label="吸引子盆积分(PECE)",
                     per_row=False):
    """批量 Caputo PECE 推进到末态: 只返回 (末态, 失败数, 末态窗口)

    专为吸引子盆的大网格初值批量设计, 与 pece_batch 的三点区别:

    1. **不存全轨迹** —— pece_batch 的 Yout 是 (n+1, N, dim), 盆地网格
       N 可达数万、n 上千, 全轨迹直接爆内存; 本函数只留末态与末态窗口,
       内存 O(dim·N·n) (历史项不可避免) 而非再叠加 O(n·N·dim) 输出。
    2. **单系统共享权重表** —— 盆地所有初值共用同一系统(同阶数向量),
       权重表只算一次 (dim, n+3); pece_batch 按 (N, dim) 复制, 此处省 N 倍。
       历史按维分块 Fh (dim, n+2, N), 每步每维一次 BLAS gemv, 无大矩阵分配。
    3. **溢出防护** —— 与整数阶盆 _advance_slice 同语义: |y|>guard 或非有限
       时该行重置回初值并清零其历史(重置行的后续演化是近似, 仅用于保持
       数组有限; 发散点的标签本就无意义, n_fail 已如实报告)。

    Parameters
    ----------
    rhs : callable(t, Y) -> (N, dim)   右端函数(P 已闭包注入)
    y0 : (N, dim)                      初值网格
    orders : (dim,)                    该系统各方程阶数(全体网格点共用)
    h : float                          步长
    n_steps : int                      总步数
    window_len / window_stride : 末态窗口, 语义同整数阶 _advance_slice
        (跨度 = window_len*window_stride 步, 每隔 stride 步存一次,
         win[window_len-1] 恒为末态; window_len<=0 时 win 为 None)
    mem_cap_gb : 历史数组内存上限(GB), 超出抛 ValueError 并给出调整建议

    Returns
    -------
    (Y (N, dim) 末态, fails int, win (window_len, N, dim) 或 None)

    代价提醒: PECE 记忆项 O(n²) —— 总代价 O(N·dim·n²), 分数阶盆请用
    较粗网格(如 60×60)+较大步长, 先小规模试跑再放大。
    """
    Y0 = np.atleast_2d(np.asarray(y0, dtype=float))
    N, dim = Y0.shape
    q = np.asarray(orders, dtype=float).ravel()
    if q.size != dim:
        raise ValueError(f"阶数向量长度 {q.size} 与维数 {dim} 不符")
    for a in np.unique(q):
        F.check_alpha(a)
    n_steps = int(n_steps)
    W_len = int(window_len) if window_len and window_len > 0 else 0
    stride = max(1, int(window_stride)) if W_len > 0 else 1
    win = np.empty((W_len, N, dim), dtype=float) if W_len > 0 else None
    start_win = max(0, n_steps - W_len * stride)

    # f 历史: (dim, n+2, N) 按维分块 -> 每步 gemv 作用在连续内存上
    Fh = np.empty((dim, n_steps + 2, N), dtype=float)
    if Fh.nbytes > float(mem_cap_gb) * (1 << 30):
        raise ValueError(
            f"分数阶吸引子盆历史内存超限: 需 {Fh.nbytes / (1 << 30):.2f} GB "
            f"(网格 {N} 点 × {n_steps} 步 × {dim} 维, 上限 {mem_cap_gb:g} GB)。"
            "PECE 每步要用全部历史(O(n²) 记忆项), 请减小网格 Nx,Ny、增大步长 "
            "dt 或缩短瞬态/采样时长后再试。")
    A, B = F.pece_weight_tables(q, n_steps + 2, h)   # (dim, n+3) 单系统共享
    tail = B[:, 1]                                    # (dim,)

    Y = Y0.copy()
    fails = np.zeros(N, dtype=np.int64)
    Fh[:, 0, :] = np.asarray(rhs(0.0, Y), dtype=float).T
    rep_every = max(1, n_steps // 40)
    for ns in range(n_steps):
        # 权重(与 pece_batch 同阶快速路径逐式相同): W[j]=A[ns+2-j]+B[ns+2-j], W[0] 无 b 项
        Wa = A[:, 1:ns + 2][:, ::-1]                  # (dim, ns+1)
        Wb = np.concatenate((np.zeros((dim, 1)),
                             B[:, 2:ns + 2][:, ::-1]), axis=1)
        W = Wa + Wb
        S = np.empty((dim, N), dtype=float)
        for d in range(dim):
            S[d] = W[d] @ Fh[d][:ns + 1, :]           # gemv, Fh 连续
        fn = Fh[:, ns, :].T                           # (N, dim)
        with np.errstate(over="ignore", invalid="ignore"):
            yp = Y0 + S.T + tail * fn                 # 预测
            fn1p = np.asarray(rhs((ns + 1) * h, yp), dtype=float)
            Ynew = Y0 + S.T + tail * fn1p             # 校正
            over = (~np.isfinite(Ynew)) | (np.abs(Ynew) > overflow_guard)
            row_over = over.any(axis=1)
            if row_over.any():
                fails += row_over
                if reset_on_fail:
                    Ynew[row_over] = Y0[row_over]
                    Fh[:, :ns + 2, row_over] = 0.0    # 清该行全部历史
            Ynew = np.where(np.isfinite(Ynew), Ynew, 0.0)
        fn1n = np.asarray(rhs((ns + 1) * h, Ynew), dtype=float)   # E: 再求值
        if row_over.any() and reset_on_fail:
            # 重置行的历史取 f(0, y0): 轨迹近似按新轨道重新演化
            fn1n[row_over] = np.asarray(rhs(0.0, Y0[row_over]),
                                        dtype=float)
        Fh[:, ns + 1, :] = fn1n.T
        Y = Ynew
        if W_len > 0:
            j = ns + 1 - start_win
            if j > 0 and j % stride == 0:
                win[j // stride - 1] = Ynew           # 末位 win[W-1] 恰为末态
        if token is not None and ns % rep_every == 0:
            token.check()
            token.report(0.5 + 0.5 * ((ns + 1) / max(n_steps, 1)),
                         progress_label)
    # per_row=True: 返回每行溢出重置次数(盆地测度扫描标 divergent 用)
    return Y, (fails if per_row else int(fails.sum())), win


# ======================================================================
# 1. 单条轨迹(时序图 / 相平面 / 相轨线)
# ======================================================================
# 最近一次分数阶积分的实际参数(步长/步数/是否被上限截断), 供运行报告显示
LAST_INFO = {}

# 分数阶 LE 计算引擎: auto(默认, numba 可用则走整循环加速) / numpy(强制
# bitwise 等价的 NumPy 路径)。临界点精确复核时设环境变量
# DYNANASYS_LE_ENGINE=numpy 后重启程序, 或在脚本里改 fengine.LYAP_ENGINE。
LYAP_ENGINE = os.environ.get("DYNANASYS_LE_ENGINE", "auto").strip().lower()

# 最近一次 LE 谱实际使用的引擎(numba / numpy)与回退原因, 供运行报告读取
LAST_LE_INFO = {}


def _make_lyap_rhs(system, Pmat, N):
    """LE 谱专用右端/雅可比快速通道, 数值与 parser 公开方法逐点相同。

    parser.ODESystem.f / jacobian 对每个分量都调一次 np.broadcast_to
    (f 为 dim 次、jacobian 为 dim*dim 次), 实测每步固定约 120 us 的
    Python 开销, 在 7 万步的 LE 谱里占比可观。这里直接调用已 lambdify
    好的 _f / _J, 预分配输出后按列赋值(numpy 自动广播), 省掉 broadcast_to。

    Pmat=None 用系统默认参数; 否则按 (N, n_par) 逐列注入, 与
    parser.ODESystem.f 的 P 处理一致。系统无 _f/_J 时回退公开方法。
    """
    dim = system.dim
    f_raw, J_raw = getattr(system, "_f", None), getattr(system, "_J", None)
    if f_raw is None or J_raw is None:
        return (lambda t, Y, P: np.asarray(system.f(t, Y, P), dtype=float),
                lambda t, Y, P: np.asarray(system.jacobian(t, Y, P), dtype=float))

    if Pmat is None:
        pcols = [system.params[p] for p in system.param_names]
    else:
        Pv = np.atleast_2d(np.asarray(Pmat, dtype=float))
        if Pv.shape[0] == 1 and N > 1:
            Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
        pcols = [Pv[:, k] for k in range(Pv.shape[1])]

    def _ff(t, Y, P):
        raw = f_raw(*([t] + [Y[:, k] for k in range(dim)] + pcols))
        out = np.empty((N, dim), dtype=float)
        for i in range(dim):
            out[:, i] = raw[i]
        return out

    def _fJ(t, Y, P):
        raw = J_raw(*([t] + [Y[:, k] for k in range(dim)] + pcols))
        out = np.empty((N, dim, dim), dtype=float)
        for i in range(dim):
            for j in range(dim):
                out[:, i, j] = raw[i][j]
        return out

    return _ff, _fJ


def _lyap_numba(system, alphas, Pmat, ic0, t_trans, t_win, h, token=None):
    """分数阶 LE 谱的 Numba 整循环加速路径; 不可用返回 None 由调用方回退。

    与 _lyap_batch_frac 数学同构(全记忆 PECE + 分段重启 QR), 但把 n_total
    步的 Python 循环、每步 (N, n) 权重临时数组与 4 次右端调用编译进一个
    njit 核, 并用 prange 按扫描点多核并行。按 16 行分块调用以便块间响应
    取消与刷新进度; 首次调用需 JIT 编译数秒, 之后按系统表达式缓存。

    返回 (N, dim) 的降序 LE 谱; 任何失败均返回 None, 由 lyapunov_spectrum
    自动回退到 bitwise 等价的 NumPy 路径(_lyap_batch_frac)。
    """
    global LAST_LE_INFO
    if LYAP_ENGINE == "numpy":
        LAST_LE_INFO = {"engine": "numpy",
                       "reason": "已强制 DYNANASYS_LE_ENGINE=numpy"}
        return None
    try:
        from . import _accel
        if not _accel._have_numba():
            LAST_LE_INFO = {"engine": "numpy", "reason": "numba 不可用"}
            return None
        kern = _accel.make_lyap_frac_kernel(system)
        if kern is None:
            LAST_LE_INFO = {"engine": "numpy", "reason": "整循环核编译失败"}
            return None
    except Exception as exc:
        LAST_LE_INFO = {"engine": "numpy", "reason": "numba 探测异常: %r" % (exc,)}
        return None

    N, dim = len(alphas), system.dim
    n_trans = int(round(float(t_trans) / h))
    n_win = int(round(float(t_win) / h))
    n_total = n_trans + n_win
    Lw = n_total + 3
    A2, B2 = F.pece_weight_tables(np.asarray(alphas, float), Lw - 1, h)
    C = np.ascontiguousarray(A2[:, :Lw - 1] + B2[:, 1:Lw])
    tail = np.ascontiguousarray(B2[:, 1])
    A2 = np.ascontiguousarray(A2)
    seg_len = max(2, int(min(n_total, max(48, int(0.5 / h)))))

    S0 = np.ascontiguousarray(np.tile(np.asarray(ic0, float), (N, 1)))
    if Pmat is None:
        P = np.tile(np.asarray(system.param_vector(), float), (N, 1))
    else:
        P = np.atleast_2d(np.asarray(Pmat, dtype=float))
        if P.shape[0] == 1 and N > 1:
            P = np.broadcast_to(P, (N, P.shape[1]))
    if P.shape[1] == 0:                 # 无参数系统: 占位列, 核源码不引用 Pn
        P = np.zeros((N, 1), dtype=float)
    P = np.ascontiguousarray(P, dtype=float)

    sums_all = np.empty((N, dim), dtype=float)
    wt_all = np.empty(N, dtype=float)
    chunk = 16
    for i0 in range(0, N, chunk):
        if token is not None:
            token.check()
            token.report(i0 / max(N, 1), "分数阶 LE 谱(Numba 整循环)")
        sl = slice(i0, min(i0 + chunk, N))
        try:
            su, wt = kern.traj(S0[sl], P[sl], A2[sl], C[sl], tail[sl],
                               float(h), n_trans, n_win, seg_len)
        except Exception as exc:
            LAST_LE_INFO = {"engine": "numpy", "reason": "核运行异常: %r" % (exc,)}
            return None
        sums_all[sl] = su
        wt_all[sl] = wt
    if token is not None:
        token.report(1.0, "分数阶 LE 谱(Numba 整循环)")
    if not (np.all(np.isfinite(sums_all)) and np.all(np.isfinite(wt_all))):
        LAST_LE_INFO = {"engine": "numpy", "reason": "核结果非有限"}
        return None
    le = sums_all / np.where(wt_all <= 0, 1.0, wt_all)[:, None]
    le.sort(axis=1)
    LAST_LE_INFO = {"engine": "numba", "chunks": (N + chunk - 1) // chunk}
    return le[:, ::-1]


def lyapunov_spectrum(system, scan_param=None, p_start=None, p_end=None,
                      n_steps=0, ic=(0.95, 0.95, 0.0), t_trans=80.0,
                      t_win=300.0, dt=0.005, param_values=None, token=None,
                      mem_len=0):
    """分数阶 Lyapunov 指数谱 (Caputo PECE + Benettin + 连续 QR)

    变分方程 ``D^α Φ = J(x) Φ`` 与状态 ``D^α x = f(x)`` 同阶, 在增广状态
    ``Z = [x; vec(Φ)]`` 上做 Caputo PECE 推进; 每步对 Φ 做 QR 重正交化并累加
    ``log|diag(R)| / (n_win·dt)`` 即各 Lyapunov 指数(降序已在 engine 端排序)。

    扫描量 scan_param
    ----------------
    * None / ""        -> 单点谱 (α 取 system.orders)
    * is_alpha_name    -> 扫描阶数 α ∈ [p_start, p_end]  (横向看 LE 随阶数变化)
    * 系统参数名       -> 扫描该参数 (α 固定为 system.orders)

    退化: 系统本身是整数阶(orders≡1)时, 直接转交 engine 的整数阶内核,
    结果与本程序整数阶 Lyapunov 谱完全一致; α 扫描中恰好 α=1 的端点亦会落到
    整数阶内核(见 _lyap_batch_frac 内的退化回填)。

    记忆: 状态 x 一律用全记忆 PECE(见 _lyap_batch_frac 说明); 形参 mem_len
    仅为接口兼容保留, 不再用于截断历史, 分岔入口亦默认关闭短记忆。
    """
    dim = system.dim
    ic0 = engine._as_ic(ic, dim)
    orders = np.asarray(getattr(system, "orders", [1.0] * dim), dtype=float)
    if np.all(np.abs(orders - 1.0) < 1e-9):
        # 系统本身是整数阶: 直接走 engine(精确, 不进分数阶分支)
        return engine.lyapunov_spectrum(
            system, scan_param, p_start, p_end, n_steps, ic, t_trans,
            t_win, dt, param_values, token)

    h = float(dt)
    if scan_param is None or (isinstance(scan_param, str)
                              and not scan_param.strip()):
        pvals = None
        N = 1
        alphas = np.array([float(orders[0])])
        Pmat = None
    elif is_alpha_name(scan_param):
        pvals = (np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
                 if param_values is None
                 else np.asarray(param_values, dtype=float))
        pvals = np.asarray(pvals, dtype=float)
        for a in pvals:
            F.check_alpha(a)
        N = len(pvals)
        alphas = pvals.copy()
        Pmat = None
    else:
        pvals = (np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
                 if param_values is None
                 else np.asarray(param_values, dtype=float))
        pvals = np.asarray(pvals, dtype=float)
        N = len(pvals)
        Pmat, _ = engine._param_matrix(system, scan_param, pvals)
        alphas = np.full(N, float(orders[0]))

    n_trans = int(round(float(t_trans) / h))
    n_win = int(round(float(t_win) / h))
    n_total = n_trans + n_win
    # 短记忆自动规则: 李雅普诺夫谱对精度敏感(尤其 α 接近 1 时核衰减极慢),
    # 故仅在 n_total 很大时才截断历史; 截断窗口也给足(≥10 个时间单位)。
    if not mem_len or mem_len <= 0:
        if n_total > 6000:
            mem_len = int(min(n_total, max(2000, 10.0 / h)))
        else:
            mem_len = 0

    le = _lyap_numba(system, alphas, Pmat, ic0, t_trans, t_win, h, token)
    if le is None:
        le = _lyap_batch_frac(system, alphas, Pmat, ic0, t_trans, t_win, h,
                              token, mem_len)
    # α=1 行退化回填(精确整数阶), 保证 α 扫描端点与整数阶结果一致
    for i in range(N):
        if alphas[i] >= 1.0 - 1e-9:
            le[i] = _lyap_row_integer(system, Pmat[i] if Pmat is not None
                                      else None, ic0, t_trans, t_win, h, token)
    # 单点谱(scan_param 为 None)返回 1D (dim,), 与 engine 整数阶内核约定一致
    if pvals is None:
        return None, le[0]
    return pvals, le


def _lyap_row_integer(system, Prow, ic0, t_trans, t_win, h, token):
    """单点整数阶 Lyapunov 谱(供 α=1 退化回填), 走 engine 公开入口的整数内核.

    这里**不直接调** ``engine._lyapunov_spectrum_integer``(各版命名/实现可能不同),
    而是把系统临时标记为"整数阶"(is_fractional=False, orders=1)后调用统一的
    ``engine.lyapunov_spectrum`` 公开入口, 让它落到本版的整数 LE 内核; 回填完再还原。
    这样可避免 is_fractional=True 时被重新分流回 fengine(否则 α=1 端点会错算成
    分数阶 PECE 而非精确整数阶), 且与八版的整数内核实现保持一致。
    """
    saved = (list(system.orders), bool(system.is_fractional),
             getattr(system, "commensurate", True),
             getattr(system, "alpha", 1.0))
    saved_params = None
    if Prow is not None:
        saved_params = dict(system.params)
        pnames = list(system.param_names)
        for k, p in enumerate(pnames):
            try:
                system.params[p] = float(Prow[k])
            except Exception:
                pass
    try:
        system.orders = [1.0] * system.dim
        system.is_fractional = False
        try:
            _, le0 = engine.lyapunov_spectrum(
                system, None, None, None, 0, tuple(ic0), t_trans, t_win, h,
                None, token)
        finally:
            system.orders, system.is_fractional = saved[0], saved[1]
            system.commensurate, system.alpha = saved[2], saved[3]
    finally:
        if saved_params is not None:
            system.params.update(saved_params)
    return np.asarray(le0, dtype=float)


def _lyap_batch_frac(system, alphas, Pmat, ic0, t_trans, t_win, h,
                     token, mem_len):
    """批量分数阶 Lyapunov 指数谱 (Caputo PECE + Benettin 分段重启 QR), 返回 (N, dim)

    变分方程 ``D^α Φ = J(x)Φ`` 与状态 ``D^α x = f(x)`` 同阶; 二者在增广状态上推进,
    但分两条独立的历史缓冲处理:

    * **状态 x 用全记忆 PECE**——x 与 Φ 解耦, 必须精确积分(不受重启影响);
    * **切空间 Φ 用"分段重启"Benettin**——每段从正交基 ``Q`` 出发, 段末对 ``Φ``
      做 QR, 累加 ``log|diag(R)|`` 得到该段各方向的 LE 增量, 再把 ``Φ`` 重置为正交
      基 ``Q`` 并清空该段 JΦ 历史, 继续下一段。

    为何必须分段重启而非"每步把 Q 反馈进历史": 分数阶 PECE 是**非局部**卷积, 历史
    里存的是真实的 ``JΦ``; 若每步把正交化后的 ``Q`` 写回历史, 会把已累积的收缩/增长
    记忆抹掉, 使切空间伪增长(旧版在此给出 +436 之类的荒谬正值)。分段重启把"度量"
    (QR 取 log|R|) 与"历史"解耦——段内仍用真实 ``JΦ`` 卷积, 只在段边界重置基线,
    既保住非局部记忆的正确性, 又靠频繁重启压制混沌放大导致的数值溢出。

    注意分数阶 LE 是**有限时间量**: 收缩方向的基本矩阵按代数律 ``E_α(−c·t^α)∼t^{−α}``
    衰减, 故其 LE 随 ``T→∞`` 趋于 0 而非常数散度; 只有真正不稳定(``Re(μ^{1/α})>0``)
    的方向才有正的渐近 LE。因此 h 越小、窗口越长结果越准, 散度约束 ``ΣLE=−div`` 仅在
    ``T→0`` 成立, 不可直接用于校验。

    参数 ``mem_len`` 在本实现中不再用于截断 x 的历史(分数阶短记忆尾差太大, 详见
    ``pece_weight_tables`` 说明); 段长由 h 自动决定(段内时间 ≤ ~0.5, 至少 48 步),
    以保证混沌放大下的数值稳定。

    α=1 端点由 ``lyapunov_spectrum`` 的退化回填走 RK4 内核, 本函数不负责。
    """
    N = len(alphas)
    dim = system.dim
    a = np.asarray(alphas, dtype=float)
    for av in np.unique(a):
        F.check_alpha(av)
    n_trans = int(round(float(t_trans) / h))
    n_win = int(round(float(t_win) / h))
    n_total = n_trans + n_win

    Lw = n_total + 3
    A2, B2 = F.pece_weight_tables(a, Lw - 1, h)         # (N, Lw)
    tail = B2[:, 1][:, None]                            # (N, 1) 末项 b(1)

    # 组合权重 C[k] = A[k] + B[k+1]: 第 n 步卷积权重即 C[n+1], C[n], ..., C[1]
    # (首项需修正为 A[n+1])。预计算一次, 每步只 1 次 O(N*n) 拷贝, 替代原来
    # concatenate(zeros, B[::-1]) + A[::-1] 的 3 次 O(N*n) 分配。
    C = A2[:, :Lw - 1] + B2[:, 1:Lw]                    # (N, Lw-1)
    ff, fj = _make_lyap_rhs(system, Pmat, N)

    # 分段长度: 段内时间 <= ~0.5, 且 >=48 步, 保证混沌放大下数值稳定
    seg_len = int(min(n_total, max(48, int(0.5 / h))))
    seg_len = max(2, seg_len)

    # ---- 状态 x: 全记忆 ----
    x0 = np.tile(np.asarray(ic0, float), (N, 1))         # (N, dim)
    Xh = np.empty((N, n_total + 2, dim), dtype=float)
    Xh[:, 0, :] = ff(0.0, x0, Pmat)

    # ---- 切空间 Φ: 分段记忆 ----
    Phih = np.empty((N, seg_len + 2, dim * dim), dtype=float)
    Phi0 = np.tile(np.eye(dim).reshape(-1), (N, 1))      # (N, dim*dim) 初值 I
    Qstart = Phi0.copy()
    J0 = fj(0.0, x0, Pmat)                                  # (N, dim, dim)
    Phih[:, 0, :] = np.einsum("nij,njk->nik", J0,
                              Phi0.reshape(N, dim, dim)).reshape(N, dim * dim)

    sums = np.zeros((N, dim))
    wtime = np.zeros(N)
    seg_start = 0
    ovf = 1.0e150                                        # 溢出保护阈值

    for ns in range(int(n_total)):                       # 生成 Z_{ns+1}
        nsp1 = ns + 1
        m = ns - seg_start

        # ---- 状态 x 全记忆 PECE ----
        # 组合权重反序 (C[nsp1], ..., C[1])。必须强制拷贝: 长度 1 的负步长
        # 切片会被 numpy 判为 contiguous, ascontiguousarray 直接返回视图,
        # 下面修正首项时会写回污染 C 表, 后续所有步权重都错。
        W = np.array(C[:, nsp1:0:-1], order="C", copy=True)
        W[:, 0] = A2[:, nsp1]                            # W[0] 无 b 项
        Sx = np.matmul(W[:, None, :], Xh[:, :nsp1, :])[:, 0, :]
        fnx = Xh[:, ns, :]
        yp_x = x0 + Sx + tail * fnx
        fn1p_x = ff((nsp1) * h, yp_x, Pmat)
        xnew = x0 + Sx + tail * fn1p_x
        xnew = np.where(np.isfinite(xnew), xnew, x0)
        Xh[:, nsp1, :] = ff(nsp1 * h, xnew, Pmat)

        # ---- 切空间 Φ 分段 PECE (局部距离权重) ----
        W_l = np.array(C[:, m + 1:0:-1], order="C", copy=True)
        W_l[:, 0] = A2[:, m + 1]
        Sphi = np.matmul(W_l[:, None, :], Phih[:, :m + 1, :])[:, 0, :]
        fnphi = Phih[:, m, :]
        yp_phi = Qstart + Sphi + tail * fnphi
        Jyp = fj((nsp1) * h, yp_phi, Pmat)
        fn1p_phi = np.einsum("nij,njk->nik", Jyp,
                             yp_phi.reshape(N, dim, dim)).reshape(N, dim * dim)
        Phinew = Qstart + Sphi + tail * fn1p_phi
        Jxn = fj(nsp1 * h, xnew, Pmat)
        Phih[:, m + 1, :] = np.einsum("nij,njk->nik", Jxn,
                                      Phinew.reshape(N, dim, dim)).reshape(N, dim * dim)

        # ---- 段边界: QR 度量 + 重启(或溢出保护) ----
        if m + 1 >= seg_len or nsp1 == n_total or np.max(np.abs(Phinew)) > ovf:
            Phi_mat = Phinew.reshape(N, dim, dim)
            d = np.empty((N, dim))
            Q = np.empty_like(Phi_mat)
            for i in range(N):
                Qi, Ri = np.linalg.qr(Phi_mat[i])
                Q[i] = Qi
                di = np.abs(np.diag(Ri))
                d[i] = np.where(di < 1e-300, 1e-300, di)
            # 仅累计落在采样窗内的那一段(按比例扣除瞬态部分)
            seg_full = (nsp1 - seg_start) * h
            win_frac = (nsp1 - max(seg_start, n_trans)) / max(1, (nsp1 - seg_start))
            win_frac = min(1.0, max(0.0, win_frac))
            if nsp1 > n_trans:
                sums += win_frac * np.log(d)
                wtime += win_frac * seg_full
            Qstart = Q.reshape(N, dim * dim)
            Phih[:] = 0.0
            Phih[:, 0, :] = np.einsum("nij,njk->nik", Jxn,
                                      Qstart.reshape(N, dim, dim)).reshape(N, dim * dim)
            seg_start = nsp1

    wtime = np.where(wtime <= 0, 1.0, wtime)
    le = sums / wtime[:, None]                           # (N,dim)/(N,1) 逐行归一
    le.sort(axis=1)
    le = le[:, ::-1]                                     # 降序, 与整数阶内核一致
    return le


def choose_step(dt, t_end, max_steps=20000):
    """确定步长: 显式 dt 优先; 否则按 max_steps 反推, 保证步数不爆"""
    if dt:
        return float(dt)
    t_end = float(t_end)
    if t_end <= 0:
        return 1e-3
    return max(t_end / float(max_steps), 1e-4)


def simulate(system, ic, t_end, n_points=8000, dt=None, max_steps=20000,
             token=None):
    """分数阶轨迹积分, 返回 (t, traj), traj 形如 (dim, n_points)

    α=1 时直接转交整数阶引擎(走 RK4/Numba);
    α<1 用 Caputo PECE。点数超过 n_points 时均匀下采样。

    实际步长与步数写入模块级 LAST_INFO(供运行报告显示)。
    """
    ic = engine._as_ic(ic, system.dim)
    if is_integer(system):
        LAST_INFO.clear()
        return engine.simulate(system, ic, t_end, n_points)

    h_req = float(dt) if dt else 0.0
    h = choose_step(dt, t_end, max_steps)
    n_step = max(int(round(float(t_end) / h)), 1)
    clamped = False
    if n_step > max_steps:                     # 兜底: 绝不越过硬上限
        h = float(t_end) / max_steps
        n_step = max_steps
        clamped = True
    LAST_INFO.clear()
    LAST_INFO.update(alpha=float(getattr(system, "alpha", 1.0)),
                     orders=list(system.orders), dt=h, n_steps=n_step,
                     dt_requested=(h_req or None), clamped=clamped)

    def rhs(t, Y):
        return system.f(t, Y, None)

    Y = pece_batch(rhs, ic[None, :], orders_of(system), h, n_step,
                   token=token, progress_label="分数阶积分")
    traj = Y[:, 0, :]                          # (n_step+1, dim)
    ts_full = np.arange(n_step + 1) * h
    M = traj.shape[0]
    if M > int(n_points):
        idx = np.linspace(0, M - 1, int(n_points)).round().astype(int)
        traj = traj[idx]
        ts = ts_full[idx]
    else:
        ts = ts_full
    return ts, traj.T


# ======================================================================
# 2. α 作为分岔参数
# ======================================================================
def alpha_bifurcation(system, a_start, a_end, n_steps,
                      ic=(0.95, 0.95, 0.0), t_trans=40.0, t_win=80.0,
                      dt=0.02, plane_var=None, plane_val=0.0,
                      direction="up", record_var=None, token=None,
                      max_steps=12000, ic_multi=None, mem_len=None):
    """把阶数 α 本身当作分岔参数: 横轴 α, 纵轴截面记录量

    做法: N = n_steps+1 个 α 值**同步**积分(右端一次向量化求值, 权重各不相同),
    丢掉瞬态后记录轨迹穿越超平面时的 record_var。

    代价 ~ N·dim·n²  (n = (t_trans+t_win)/dt), 故用 max_steps 限制单条轨道
    步数: 超出时自动放大步长。请先用小步数试跑。

    ic_multi : 多初值组(list of tuple/list), 每组各扫一遍全区间并分组返回,
        用于区分多个吸引子(曲线重合=同一吸引子, 分裂=多个吸引子); 与
        engine.bifurcation 的 ic_multi 语义一致。None/单组 = 旧行为。
    mem_len  : 短记忆长度。**分岔图默认全历史(0)**——Caputo 权重按 t^{-α}
        幂律衰减, 截断尾差 O(L^{-α}) 会造出低 α 伪水平线与 1e27 量级野点;
        仅显式传入正数时才启用, 供性能/回归对照用, 不保证定性正确。
    """
    dim = system.dim
    pv = dim - 1 if plane_var is None else engine._var_index(system, plane_var)
    rv = 0 if record_var is None else engine._var_index(system, record_var)
    ic0 = engine._as_ic(ic, dim)

    values = np.linspace(float(a_start), float(a_end), int(n_steps) + 1)
    for v in values:
        F.check_alpha(v)
    N = len(values)
    h = float(dt) if dt else 0.02
    total_t = float(t_trans) + float(t_win)
    n_total = max(int(round(total_t / h)), 1)
    clamped = False
    if n_total > max_steps:                    # 步数上限 -> 自动放大步长
        h = total_t / max_steps
        n_total = max_steps
        clamped = True
    n_trans = max(int(round(float(t_trans) / h)), 0)
    # 分岔图默认禁用短记忆: Caputo 权重按 t^{-α} 幂律衰减, 截断尾差
    # O(L^{-α}) 在 α<1 时会造出低 α 伪水平线与 1e27 量级野点(定性失真)。
    # 仅调用方显式传 mem_len>0 时启用, 供性能/回归对照用。
    mem_len = int(mem_len) if (mem_len and mem_len > 0) else 0
    LAST_INFO.clear()
    LAST_INFO.update(alpha="α 扫描", orders=list(values), dt=h,
                     n_steps=int(n_total), dt_requested=(float(dt) or None),
                     clamped=clamped, n_alpha=int(N), mem_len=mem_len)

    # 多初值分组: 与 param_bifurcation 同构(各组初值不同, α 序列相同)
    if ic_multi is not None:
        groups = [np.asarray(engine._as_ic(g, dim), dtype=float) for g in ic_multi]
        groups = groups if groups else [ic0]
    else:
        groups = [ic0]
    multi = len(groups) > 1

    if multi:
        av = np.tile(values, len(groups))       # (N*G,) 每组重复一遍 α
        Y0 = np.empty((N * len(groups), dim), dtype=float)
        for gi, g in enumerate(groups):
            Y0[gi * N:(gi + 1) * N] = g
    else:
        av = values                             # 同阶系统 -> (N,) 触发快速路径
        Y0 = np.tile(ic0, (N, 1))

    def rhs(t, Y):
        return system.f(t, Y, None)

    bx, by, bg = [], [], []

    def on_step(ns, Yprev, Ynew):
        if ns < n_trans:                       # 瞬态段不采样
            return
        a = Yprev[:, pv] - plane_val
        b = Ynew[:, pv] - plane_val
        if direction == "up":
            m = (a <= 0) & (b > 0)
        elif direction == "down":
            m = (a >= 0) & (b < 0)
        else:
            m = a * b <= 0
        m &= (a != b)
        if m.any():
            frac = a[m] / (a[m] - b[m])
            bx.append(av[m])
            by.append(Yprev[m, rv] + frac * (Ynew[m, rv] - Yprev[m, rv]))
            bg.append(np.nonzero(m)[0] // N)    # 按 α 行号归组

    pece_batch(rhs, Y0, av, h, n_total, token=token, on_step=on_step,
               progress_label="α 分岔扫描", mem_len=mem_len)

    xs = np.concatenate(bx) if bx else np.array([])
    ys = np.concatenate(by) if by else np.array([])
    gb = np.concatenate(bg) if bg else np.array([], dtype=int)
    if multi:
        gx, gy = [], []
        for gi in range(len(groups)):
            sel = (gb == gi)
            gx.append(xs[sel]); gy.append(ys[sel])
        out_xs, out_ys = gx, gy
    else:
        out_xs, out_ys = xs, ys

    n_pts = (int(sum(int(v.size) for v in out_xs))
             if multi else int(out_xs.size))
    info = {
        "mode": "alpha-scan(batch PECE)",
        "n_points": n_pts,
        "method": "poincare",
        "method_fallback": False,
        "n_steps": int(N),
        "scan_param": "α",
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "dt": h,
        "t_trans": float(t_trans),
        "t_win": float(t_win),
        "n_groups": len(groups),
        "ic_groups": [g.tolist() for g in groups] if multi else None,
        "mem_len": mem_len,
    }
    if n_pts:
        if multi:
            flat = (np.concatenate([g for g in out_ys if g.size])
                    if any(g.size for g in out_ys) else np.array([]))
            if flat.size:
                info["y_range"] = (float(flat.min()), float(flat.max()))
        else:
            info["y_range"] = (float(out_ys.min()), float(out_ys.max()))
    return out_xs, out_ys, info


# ======================================================================
# 2b. 普通参数(a/b/c/d...)作为分岔参数(分数阶系统)
# ======================================================================
def param_bifurcation(system, scan_param, p_start, p_end, n_steps,
                      ic=(0.95, 0.95, 0.0), t_trans=100.0, t_win=300.0,
                      dt=0.02, plane_var=None, plane_val=0.0,
                      direction="up", record_var=None, token=None,
                      ic_multi=None, mode="fixed", method="poincare",
                      max_steps=12000, mem_len=None):
    """分数阶系统的普通参数(非 α)分岔: 横轴=扫描参数, 纵轴=截面记录量。

    与 engine.bifurcation 的批量路径**同构**: 用 pece_batch 把 N 个参数值
    同步积分, 参数通过 per-row 参数矩阵 P 注入右端(而非写死 system.params 单值),
    丢掉瞬态后按截面/局部极大采样。唯一区别是积分器换成 Caputo PECE。

    α=1 系统不会走到这里(由 engine.bifurcation 的 is_fractional 分流判定);
    本函数假定 system.is_fractional 为 True, 即 0<α<1 的真分数阶。

    mode   : 'fixed'(默认, 向量化批量) | 'continuation'(串行, 上一参数终态
             作下一参数初值, 仅用第一组初值)
    method : 'poincare'(默认) | 'max'(局部极大值法); poincare 无穿越点自动回退 max
    ic_multi: 多初值组, 每组各扫一遍全区间并分组返回(同 engine.bifurcation)
    mem_len : 短记忆长度, 默认 0(全历史); 分岔图不自动启用短记忆, 详见
              alpha_bifurcation 的说明。
    """
    dim = system.dim
    pv = dim - 1 if plane_var is None else engine._var_index(system, plane_var)
    rv = 0 if record_var is None else engine._var_index(system, record_var)
    ic0 = engine._as_ic(ic, dim)
    values = np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
    N = len(values)

    if ic_multi is not None:
        groups = [np.asarray(engine._as_ic(g, dim), dtype=float) for g in ic_multi]
        groups = groups if groups else [ic0]
    else:
        groups = [ic0]
    multi = len(groups) > 1

    if mode == "continuation":
        xs, ys, info = _param_bifurcation_continuation(
            system, scan_param, values, groups, dim, pv, rv,
            t_trans, t_win, dt, plane_val, direction, token, max_steps)
        return xs, ys, info

    # ---------------- 固定模式: 向量化 PECE 批量 ----------------
    P0, col = engine._param_matrix(system, scan_param, values)
    if multi:
        P = np.tile(P0, (len(groups), 1))
        Y0 = np.empty((N * len(groups), dim), dtype=float)
        for gi, g in enumerate(groups):
            Y0[gi * N:(gi + 1) * N] = g
    else:
        P = P0
        Y0 = np.tile(ic0, (N, 1))
    M = Y0.shape[0]

    h = float(dt) if dt else 0.02
    total_t = float(t_trans) + float(t_win)
    n_total = max(int(round(total_t / h)), 1)
    clamped = False
    if n_total > max_steps:                       # 步数上限 -> 放大步长
        h = total_t / max_steps
        n_total = max_steps
        clamped = True
    n_trans = max(int(round(float(t_trans) / h)), 0)
    # 同 alpha_bifurcation: 分岔默认全历史, 不自动启用短记忆(尾差会失真)。
    mem_len = int(mem_len) if (mem_len and mem_len > 0) else 0
    LAST_INFO.clear()
    LAST_INFO.update(alpha=float(getattr(system, "alpha", 1.0)),
                     orders=list(system.orders), dt=h, n_steps=int(n_total),
                     dt_requested=(float(dt) or None), clamped=clamped,
                     scan_param=scan_param)

    # 阶数: 每个"系统"的阶数即 system.orders(广播成 (M, dim))
    av = np.broadcast_to(np.asarray(system.orders, dtype=float), (M, dim))

    def rhs(t, Y):
        return system.f(t, Y, P)

    def _run(mth):
        bx, by, bg = [], [], []
        state = {"prev": None}

        def on_step(ns, Yprev, Ynew):
            prev2 = state["prev"]
            state["prev"] = Yprev
            if ns < n_trans:
                return
            if mth == "max":
                if prev2 is not None:
                    m = ((prev2[:, rv] < Yprev[:, rv]) &
                         (Yprev[:, rv] >= Ynew[:, rv]))
                    if m.any():
                        bx.append(P[m, col]); by.append(Yprev[m, rv])
                        bg.append(np.nonzero(m)[0] // N)
            else:
                a = Yprev[:, pv] - plane_val
                b = Ynew[:, pv] - plane_val
                if direction == "up":
                    m = (a <= 0) & (b > 0)
                elif direction == "down":
                    m = (a >= 0) & (b < 0)
                else:
                    m = a * b <= 0
                m &= (a != b)
                if m.any():
                    frac = a[m] / (a[m] - b[m])
                    bx.append(P[m, col])
                    by.append(Yprev[m, rv] + frac * (Ynew[m, rv] - Yprev[m, rv]))
                    bg.append(np.nonzero(m)[0] // N)

        pece_batch(rhs, Y0, av, h, n_total, token=token, on_step=on_step,
                   progress_label="分数阶参数分岔", mem_len=mem_len)
        return bx, by, bg

    bx, by, bg = _run(method)
    fallback = False
    if method == "poincare" and not bx:           # 无穿越点 -> 自动回退局部极大
        fallback = True
        bx, by, bg = _run("max")

    xs = np.concatenate(bx) if bx else np.array([])
    ys = np.concatenate(by) if by else np.array([])
    gb = np.concatenate(bg) if bg else np.array([], dtype=int)
    if multi:
        gx, gy = [], []
        for gi in range(len(groups)):
            sel = (gb == gi)
            gx.append(xs[sel]); gy.append(ys[sel])
        out_xs, out_ys = gx, gy
    else:
        out_xs, out_ys = xs, ys

    n_pts = (int(sum(int(v.size) for v in out_xs))
             if multi else int(out_xs.size))
    info = {
        "mode": "fixed(batch PECE)",
        "n_points": n_pts,
        "method": "max" if fallback else method,
        "method_fallback": fallback,
        "n_steps": int(N),
        "scan_param": scan_param,
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "n_groups": len(groups),
        "ic_groups": [g.tolist() for g in groups] if multi else None,
    }
    if n_pts:
        if multi:
            flat = (np.concatenate([g for g in out_ys if g.size])
                    if any(g.size for g in out_ys) else np.array([]))
            if flat.size:
                info["y_range"] = (float(flat.min()), float(flat.max()))
                info["y_range_per_group"] = [
                    (float(g.min()), float(g.max())) if g.size else None
                    for g in out_ys]
        else:
            info["y_range"] = (float(out_ys.min()), float(out_ys.max()))
    return out_xs, out_ys, info


def _param_bifurcation_continuation(system, scan_param, values, groups, dim,
                                    pv, rv, t_trans, t_win, dt, plane_val,
                                    direction, token, max_steps):
    """分数阶接续法分岔(串行): 上一参数终态作下一参数初值。仅用第一组初值。"""
    xs, ys = [], []
    g0 = groups[0]
    prev = np.array(g0, dtype=float)
    saved = dict(system.params)                   # 快照, 结束后还原
    try:
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(k / len(values), f"{scan_param}={c:.4f}")
            system.params[scan_param] = float(c)
            # 瞬态段
            _, tr1 = simulate(system, prev, t_trans, dt=dt, max_steps=max_steps)
            prev = tr1[:, -1].copy()
            # 采样窗(保留全分辨率供截面判定)
            h = choose_step(dt, t_win, max_steps)
            nw = max(int(round(float(t_win) / h)), 1)
            _, tr2 = simulate(system, prev, t_win, dt=dt,
                              n_points=nw + 1, max_steps=max_steps)
            traj = tr2                               # (dim, nw+1)
            seq = traj[pv] - plane_val
            rec = traj[rv]
            a = seq[:-1]; b = seq[1:]
            if direction == "up":
                m = (a <= 0) & (b > 0)
            elif direction == "down":
                m = (a >= 0) & (b < 0)
            else:
                m = a * b <= 0
            m &= (a != b)
            if m.any():
                frac = a[m] / (a[m] - b[m])
                xs.append(np.full(int(m.sum()), float(c)))
                ys.append(rec[:-1][m] + frac * (rec[1:][m] - rec[:-1][m]))
            prev = traj[:, -1].copy()
    finally:
        system.params.clear()
        system.params.update(saved)
    xs = np.concatenate(xs) if xs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])
    info = {
        "mode": "continuation(serial PECE)",
        "n_points": int(xs.size),
        "method": "poincare",
        "method_fallback": False,
        "n_steps": len(values),
        "scan_param": scan_param,
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "n_groups": len(groups),
        "ic_groups_dropped": (len(groups) - 1) if len(groups) > 1 else 0,
    }
    if xs.size:
        info["y_range"] = (float(ys.min()), float(ys.max()))
    return xs, ys, info


# ======================================================================
# 3. α = 1: 最大 Lyapunov 指数 与 庞加莱截面
# ======================================================================
def max_lyapunov_alpha1(system, ic=(0.95, 0.95, 0.0), t_trans=80.0,
                        t_win=300.0, dt=0.005, token=None):
    """α=1 时的最大 Lyapunov 指数(Benettin + 连续 QR, 复用第一代内核)

    返回 (lambda_max, spectrum)
    """
    if not is_integer(system):
        raise ValueError(
            "max_lyapunov_alpha1 是 α=1 专用的便捷封装, 只接受整数阶系统; "
            "分数阶 (0<α<1) 请改用统一入口 engine.lyapunov_spectrum 或 "
            "fengine.lyapunov_spectrum (Caputo PECE + 变分方程 + 分段重启 QR)。")
    _, le = engine.lyapunov_spectrum(system, None, ic=ic, t_trans=t_trans,
                                     t_win=t_win, dt=dt, token=token)
    le = np.asarray(le, dtype=float).ravel()
    return float(le[0]), le


def poincare_section(system, ic, t_trans=100.0, t_win=300.0, dt=0.005,
                     plane_var=None, plane_val=0.0, direction="up",
                     record_var=None, token=None):
    """庞加莱截面(任意 α 均可; α=1 时走第一代 RK4 内核)

    返回 (vals, info), 与 engine.poincare_section 完全一致。
    """
    return engine.poincare_section(
        system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
        plane_var=plane_var, plane_val=plane_val, direction=direction,
        record_var=record_var, token=token)


# ======================================================================
# 4. 分数阶平衡点: 雅可比 / 特征多项式 / 特征根 / Matignon 判据
# ======================================================================
def charpoly_coeffs(J):
    """特征多项式系数(最高次在前), 实矩阵自动取实部"""
    return np.real_if_close(np.poly(np.asarray(J, dtype=float)), tol=1000).real


def fractional_equilibria(system, alpha=None):
    """平衡点 + 整数阶分类 + 分数阶(Matignon)判据 + 临界阶数 + 特征多项式

    返回 list[dict], 每项含:
        point, eigs, type(整数阶), ftype(分数阶), fdetail, alpha_star, poly
    """
    base = engine.equilibria(system)
    a = float(alpha) if alpha is not None else float(getattr(system, "alpha", 1.0))
    for e in base:
        ev = np.atleast_1d(np.asarray(e["eigs"], dtype=complex))
        if system.commensurate:
            ft, detail = F.fractional_stability(ev, a)
            a_star, _ = F.critical_alpha(ev)
        else:
            ft, detail = "非同阶系统(判据不适用)", ""
            a_star, _ = F.critical_alpha(ev)
        e["ftype"] = ft
        e["fdetail"] = detail
        e["alpha_star"] = a_star
        e["alpha"] = a
        try:
            J = system.jacobian(0.0, np.asarray(e["point"])[None, :])[0]
            e["poly"] = charpoly_coeffs(J)
        except Exception:
            e["poly"] = None
    return base


def format_fractional_equilibria(eqs, alpha=None):
    """把 fractional_equilibria 的结果格式化为报告文本"""
    if not eqs:
        return "[平衡点] 未找到实平衡点"
    a = float(alpha) if alpha is not None else float(eqs[0].get("alpha", 1.0))
    lines = [f"[平衡点] 共 {len(eqs)} 个 (分数阶判据 α={a:g}):"]
    for n, e in enumerate(eqs):
        lines.append("    (" + ", ".join(f"{v:g}" for v in e["point"]) +
                     f")  整数阶类型: {e['type']}")
        if e.get("free"):
            lines.append("        [非孤立] 沿 " + ", ".join(e["free"]) +
                         " 方向连续 —— 该方向上的点都是平衡点")
        lines.append("        特征值: " +
                     ", ".join(f"{complex(z):.4f}" for z in
                               np.atleast_1d(e["eigs"])))
        if e.get("ftype"):
            lines.append(f"        分数阶(α={a:g}): {e['ftype']}"
                         + (f" —— {e['fdetail']}" if e.get("fdetail") else ""))
        if e.get("alpha_star") is not None:
            lines.append(f"        临界阶数 α* = {e['alpha_star']:.4f}"
                         f"  (α < α* 时该点渐近稳定)")
    return "\n".join(lines)


# ======================================================================
# 5. 自检: 用解析解标定 PECE
# ======================================================================
def selftest_pece(alpha=0.75, h=0.01, t_end=1.0):
    """D^α x = −t, x(0)=0 的解析解 x = −t^{α+1}/Γ(α+2)

    该问题初值相容(f(0)=0), 解光滑, PECE 应达到机器精度级。
    返回 (max_abs_err, n_steps)
    """
    import sympy as sp
    from .parser import ODESystem

    sysm = ODESystem([f"D^{alpha:g} x = -t"], variables=["x"], params={},
                     alpha=alpha)

    def rhs(t, Y):
        return -np.full(Y.shape[0], float(t))

    n = int(round(t_end / h))
    Y = pece_batch(rhs, np.zeros((1, 1)), np.array([alpha]), h, n)
    num = Y[:, 0, 0]
    t = np.arange(n + 1) * h
    exact = -(t ** (alpha + 1.0)) / float(sp.gamma(alpha + 2.0))
    return float(np.max(np.abs(num - exact))), n
