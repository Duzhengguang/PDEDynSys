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
               progress_label="PECE", mem_len=0, predictor="trapezoid"):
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
    predictor : {"trapezoid", "rectangle"}
        预测器口径。默认 "trapezoid" = 现有线性插值预测(末点复用 f_n),
        二阶精度; "rectangle" = 论文 Diethelm PECE 的分段常值预测,
        b_j = h^α/Γ(α+1)[(n+1−j)^α−(n−j)^α], 权重恰为 a(m)+b(m)
        (同下标, 数值验证 bitwise 等价)。校正器两口径完全相同,
        仅预测步不同。用于严格复现论文数值。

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
    pred_rect = str(predictor).lower().startswith("rect")
    if not pred_rect and str(predictor).lower() not in ("trapezoid", "trap"):
        raise ValueError(f"未知 predictor={predictor!r}; 可选 "
                         "'trapezoid'(默认) / 'rectangle'")

    L = int(n_steps) + 3
    if per_eq:
        A_tab, B_tab = F.pece_weight_tables(av.ravel(), L - 1, h)
        A3 = A_tab.reshape(N, dim, L).transpose(0, 2, 1)     # (N, L, dim)
        B3 = B_tab.reshape(N, dim, L).transpose(0, 2, 1)
        tail = B3[:, 1, :]                                    # (N, dim)
        Wp3 = A3 + B3 if pred_rect else None                  # 论文矩形预测权重
    else:
        A2, B2 = F.pece_weight_tables(av[:, 0], L - 1, h)     # (N, L)
        A3, B3 = A2, B2
        tail = B2[:, 1][:, None]                              # (N, 1)
        # 组合权重 C[k]=A[k]+B[k+1]: 热循环里原做法每步要 3 次 O(N·n) 分配
        # (A2[:,1:ns+2][:,::-1] / concatenate(zeros,B2[...,::-1]) / Wa+Wb)。
        # 预计算 C 后每步只需一次连续拷贝 + 修正 W[:,0]。与 LE 谱 _lyap_batch_frac
        # 同构优化; C 表形状 (N, L-1), L=n_steps+3。
        C2 = A2[:, :L - 1] + B2[:, 1:L]                      # 组合权重 (N, L-1)
        Wp2 = A2 + B2 if pred_rect else None                  # 论文矩形预测权重 (N, L)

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
            # 优化: 每步一次连续拷贝替代原 3 次 O(N·n) 分配。必须 order="C",
            # copy=True —— 否则 ns=0/N=1 时 C[:, nsp1:0:-1] 返回视图, 对
            # W[:,0] 的修正会写回污染 C 表(LE 谱优化踩过此坑)。
            W = np.array(C2[:, nsp1:0:-1], order="C", copy=True)
            W[:, 0] = A2[:, nsp1]
            if mem and nsp1 > mem:
                S = np.matmul(W[:, None, -mem:],
                              Fh[:, nsp1 - mem:nsp1, :])[:, 0, :]
            else:
                S = np.matmul(W[:, None, :], Fh[:, :nsp1, :])[:, 0, :]

        fn = Fh[:, ns, :]
        if pred_rect:
            # 论文 Diethelm PECE 预测: yp = y₀ + Σ_{j=0}^{ns} b_j f_j,
            # b_j = h^α/Γ(α+1)[(ns+1−j)^α−(ns−j)^α] = a(m)+b(m), m=ns+1−j。
            # 注意矩形预测**没有** tail 项(末点不复用 f_n)。
            if per_eq:
                Wpr = Wp3[:, 1:nsp1 + 1, :][:, ::-1, :]
                Sp = np.einsum("nld,nld->nd", Wpr, Fh[:, :nsp1, :])
            else:
                Wpr = Wp2[:, 1:nsp1 + 1][:, ::-1]
                Sp = np.matmul(Wpr[:, None, :], Fh[:, :nsp1, :])[:, 0, :]
            yp = Y0 + Sp
        else:
            yp = Y0 + S + tail * fn                            # 梯形预测(默认)
        fn1p = np.asarray(rhs((ns + 1) * h, yp), dtype=float)  # 求值
        Ynew = Y0 + S + tail * fn1p                            # 校正(两口径相同)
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


def _lyap_numba(system, alphas, Pmat, ic0, t_trans, t_win, h, token=None,
                phi_delayed=False):
    """分数阶 LE 谱的 Numba 整循环加速路径; 不可用返回 None 由调用方回退。

    与 _lyap_batch_frac 数学同构(全历史 PECE + QR 历史同步重标度), 但把
    n_total 步的 Python 循环、每步 (N, n) 权重临时数组与 4 次右端调用编译进
    一个 njit 核, 并用 prange 按扫描点多核并行。按 16 行分块调用以便块间响应
    取消与刷新进度; 首次调用需 JIT 编译数秒, 之后按系统表达式缓存。

    返回 (N, dim) 的降序 LE 谱; 任何失败均返回 None, 由 lyapunov_spectrum
    自动回退到数学同构的 NumPy 路径(_lyap_batch_frac)。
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
    qr_every = max(2, int(min(n_total, max(48, int(0.5 / h)))))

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
                               float(h), n_trans, n_win, qr_every,
                               1 if phi_delayed else 0)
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
                      mem_len=0, phi_delayed=False):
    """分数阶 Lyapunov 指数谱 (全历史 Caputo PECE + Benettin QR)

    变分方程 ``D^α Φ = J(x) Φ`` 与状态 ``D^α x = f(x)`` 同阶, 二者各自用
    全历史 PECE 推进; 每隔若干步对 Φ 做 QR 重正交化并把**整段 JΦ 历史同步
    右乘 R^{-1}**(变分方程线性, 重标度合法), 累加 ``log|diag(R)| / (n_win·dt)``
    即各 Lyapunov 指数(降序已在 engine 端排序)。注意分数阶 LE 为有限时间量:
    收缩方向按 ``t^{−α}`` 代数衰减, 负指数随窗口趋 0, ``ΣLE=⟨∇·F⟩`` 不适用。

    扫描量 scan_param
    ----------------
    * None / ""        -> 单点谱 (α 取 system.orders)
    * is_alpha_name    -> 扫描阶数 α ∈ [p_start, p_end]  (横向看 LE 随阶数变化)
    * 系统参数名       -> 扫描该参数 (α 固定为 system.orders)

    口径 phi_delayed (v2.39.0 新增, 默认 False)
    ----------------
    * False (P 口径): Φ 从 t=0 以 I 起步全程演化, 瞬态段不计分 —— 收缩方向
      读数为 -(α/T)·ln(1+T/t₀), 收缩率在比值中相消, 随瞬态时长漂移。
    * True  (D 口径, 「瞬态不推变分」): 瞬态段只积分状态 x, 变分方程在
      t_trans 处以 Φ=I 局部重起步(g[0]=J(x(t_trans))·I, 严格等价于从 t_trans
      重启 P 递推; n_trans=0 时 D ≡ P)。负部保留 ln|收缩率| 信息且与瞬态
      无关, 但仍是有限时间量(~ -(α·lnT)/T 主导), 不是渐近常数。λ₁(混沌
      判据)两口径一致。仅对分数阶分支生效。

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

    le = _lyap_numba(system, alphas, Pmat, ic0, t_trans, t_win, h, token,
                     phi_delayed)
    if le is None:
        le = _lyap_batch_frac(system, alphas, Pmat, ic0, t_trans, t_win, h,
                              token, mem_len, phi_delayed)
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
                     token, mem_len, phi_delayed=False):
    """批量分数阶 Lyapunov 指数谱 (全历史 Caputo PECE + Benettin QR), 返回 (N, dim)

    变分方程 ``D^α Φ = J(x)Φ`` 与状态 ``D^α x = f(x)`` 同阶, 二者各自用**全历史**
    PECE 积分。切空间每隔 ``qr_every`` 步做一次 QR 正交化并累加 ``log|diag R|``;
    归一化时把**整段 JΦ 历史同步右乘 ``R^{-1}``**——变分方程对 Φ 线性齐次,
    右乘常数矩阵是合法重标度, 非局部卷积历史因此不被破坏。

    历史修正(本轮修复)
    ------------------
    旧实现「分段重启」(每段清空 ``Phih`` 并把基置为 Q)等价于每 0.5 时间单位把
    Caputo 导数的时间原点重开一次: 稳定方向的代数衰减 ``E_α(−c·t^α)∼t^{−α}``
    被换成每段的短时增长, 实测 ``LE ≈ λ·t_seg^{α−1}`` —— 由**段长**决定而非
    由系统决定。常系数线性系统 ``diag(−2,−1,+0.5)``、α=0.95 上旧实现给出
    ``[0.532, −1.041, −2.047]``, 解析真值 ``[0.4821, −0.089, −0.098]``,
    而伪值公式恰给 ``−1.035 / −2.070``。只重置当前 Φ 而不同步历史会造成
    ``+436`` 量级伪增长, 故正解是同步重标度, 而非清空历史。

    ``jacobian`` 求值点: 切空间预测步在**状态预测值 ``yp_x``** 处求 J。旧实现
    误把 ``(N, dim*dim)`` 的 Φ 展平当状态传入 ``fj``, 后者只取前 ``dim`` 列。

    理论边界: 分数阶 LE 是**有限时间量**。收缩模式按 ``E_α(−c·t^α)∼t^{−α}``
    代数衰减, 故负指数随 ``T→∞`` 趋于 0 而非常数; 只有不稳定方向
    ``Re(μ^{1/α})>0`` 才有正的渐近 LE。``ΣLE = ⟨∇·F⟩`` 的 Liouville 强自检
    在分数阶下**不适用**, 不可用于校验。

    ``qr_every`` 只影响数值稳定性, 不影响结果(由 ``verify_le_fullmem.py`` 回归守护)。
    ``mem_len`` 仅为接口兼容保留, 状态 x 一律全历史。α=1 端点由
    ``lyapunov_spectrum`` 退化回填走 RK4 内核, 本函数不负责。
    """
    alphas = np.asarray(alphas, dtype=float)
    N = len(alphas)
    dim = system.dim
    dd = dim * dim

    # 分块: 全历史 JΦ 缓冲 (N, n_total, dim, dim) 在默认口径 N=61/n=70000
    # 约 308 MB; 按 8 行分块把峰值压到 ~40 MB, 并让 token 有机会响应取消。
    chunk = 8
    if N > chunk:
        out = np.empty((N, dim), dtype=float)
        Pfull = None if Pmat is None else np.asarray(Pmat)
        for i0 in range(0, N, chunk):
            sl = slice(i0, min(i0 + chunk, N))
            Psub = None if Pfull is None else Pfull[sl]
            if token is not None:
                token.check()
                token.report(i0 / float(N), "分数阶 LE 谱(全历史 Benettin)")
            out[sl] = _lyap_batch_frac(system, alphas[sl], Psub, ic0,
                                      t_trans, t_win, h, token, mem_len,
                                      phi_delayed)
        return out

    for av in np.unique(alphas):
        F.check_alpha(av)
    n_trans = int(round(float(t_trans) / h))
    n_win = int(round(float(t_win) / h))
    n_total = n_trans + n_win
    Lw = n_total + 3
    A2, B2 = F.pece_weight_tables(alphas, Lw - 1, h)
    C = A2[:, :Lw - 1] + B2[:, 1:Lw]                # 组合权重
    tail = B2[:, 1][:, None]
    ff, fj = _make_lyap_rhs(system, Pmat, N)
    qr_every = max(2, int(min(n_total, max(48, int(0.5 / h)))))

    # ---- 状态 x: 全记忆 ----
    x0 = np.tile(np.asarray(ic0, float), (N, 1))
    Xh = np.empty((N, n_total + 2, dim), dtype=float)
    Xh[:, 0, :] = ff(0.0, x0, Pmat)

    # ---- 切空间 Φ: 全历史, 历史项为 g_j = J(x_j) Φ_j ----
    Phi0 = np.tile(np.eye(dim), (N, 1, 1))
    if phi_delayed:
        # D 口径(瞬态不推变分): Φ 的 Caputo 原点取在 t_trans, 只保留窗口局部
        # 历史 g[j] = J(x_{n_trans+j})·Φ_j, 递推与 P 口径完全同构(权重平移不变)。
        Gh = np.zeros((N, n_win + 2, dim, dim), dtype=float)
        if n_trans == 0:
            Gh[:, 0, :, :] = fj(0.0, x0, Pmat)        # g[0] = J(x_0)·I
    else:
        Gh = np.empty((N, n_total + 2, dim, dim), dtype=float)
        Gh[:, 0, :, :] = fj(0.0, x0, Pmat)            # J(x0) @ I
    D0 = Phi0.copy()                                  # 当前标度下的初值
    sums = np.zeros((N, dim))
    t_acc = np.zeros(N)
    last = np.zeros(N, dtype=int)

    for ns in range(int(n_total)):                    # 生成 Z_{ns+1}
        nsp1 = ns + 1
        W = np.array(C[:, nsp1:0:-1], order="C", copy=True)
        W[:, 0] = A2[:, nsp1]

        Sx = np.matmul(W[:, None, :], Xh[:, :nsp1, :])[:, 0, :]
        yp_x = x0 + Sx + tail * Xh[:, ns, :]
        fn1p_x = ff(nsp1 * h, yp_x, Pmat)
        xnew = x0 + Sx + tail * fn1p_x
        xnew = np.where(np.isfinite(xnew), xnew, x0)
        Xh[:, nsp1, :] = ff(nsp1 * h, xnew, Pmat)

        if phi_delayed and nsp1 <= n_trans:
            if nsp1 == n_trans:
                # g[0] = J(x(t_trans))·I: 局部递推的历史首项(与 P 口径的
                # g[0] = J(x_0)·I 同构), 使 D 口径严格等价于"从 t_trans 重启
                # P 递推"; n_trans=0 时 D ≡ P。
                Gh[:, 0, :, :] = fj(n_trans * h, xnew, Pmat)
            continue                                  # 瞬态段不推变分方程

        if phi_delayed:
            kp1 = nsp1 - n_trans                      # 局部步数 (>=1)
            Wl = np.array(C[:, kp1:0:-1], order="C", copy=True)
            Wl[:, 0] = A2[:, kp1]
            Sphi = np.matmul(Wl[:, None, :],
                             Gh[:, :kp1, :, :].reshape(N, kp1, dd))[:, 0, :]
            yp_phi = (D0.reshape(N, dd) + Sphi
                      + tail * Gh[:, kp1 - 1, :, :].reshape(N, dd))
        else:
            Sphi = np.matmul(W[:, None, :],
                             Gh[:, :nsp1, :, :].reshape(N, nsp1, dd))[:, 0, :]
            yp_phi = (D0.reshape(N, dd) + Sphi
                      + tail * Gh[:, ns, :, :].reshape(N, dd))
        Jyp = fj(nsp1 * h, yp_x, Pmat)                # 状态预测值处求 J
        fn1p = np.einsum("nij,njk->nik", Jyp,
                         yp_phi.reshape(N, dim, dim)).reshape(N, dd)
        Phinew = D0.reshape(N, dd) + Sphi + tail * fn1p
        ok = np.all(np.isfinite(Phinew), axis=1)
        Phinew = np.where(ok[:, None], Phinew, D0.reshape(N, dd))
        Jxn = fj(nsp1 * h, xnew, Pmat)
        if phi_delayed:
            Gh[:, kp1, :, :] = np.einsum("nij,njk->nik", Jxn,
                                         Phinew.reshape(N, dim, dim))
        else:
            Gh[:, nsp1, :, :] = np.einsum("nij,njk->nik", Jxn,
                                          Phinew.reshape(N, dim, dim))

        # ---- QR 度量 + 历史同步重标度(不清空历史) ----
        overflow = np.max(np.abs(Phinew)) > 1.0e100
        if phi_delayed:
            do_qr = (kp1 % qr_every == 0) or (kp1 == n_win) or overflow
        else:
            do_qr = (nsp1 % qr_every == 0) or (nsp1 == n_total) or overflow
        if do_qr:
            Pm = Phinew.reshape(N, dim, dim)
            d = np.empty((N, dim))
            M = np.empty_like(Pm)
            for i in range(N):
                _, Ri = np.linalg.qr(Pm[i])
                di = np.abs(np.diag(Ri))
                d[i] = np.where(di < 1e-300, 1e-300, di)
                try:
                    M[i] = np.linalg.inv(Ri)
                except np.linalg.LinAlgError:
                    M[i] = np.eye(dim)
                    d[i] = 1.0
            if phi_delayed:
                # D 口径: QR 全部落在采样窗内, 全额计分(局部步数差)
                sums += np.log(d)
                t_acc += (kp1 - last) * h
                D0 = D0 @ M
                Gh[:, :kp1 + 1, :, :] = (Gh[:, :kp1 + 1, :, :]
                                         @ M[:, None, :, :])
                last.fill(kp1)
            else:
                t_start = np.maximum(last, n_trans)
                win_steps = np.maximum(0, nsp1 - t_start)
                frac = (win_steps / np.maximum(1, nsp1 - last))[:, None]
                sums += frac * np.log(d)
                t_acc += win_steps * h
                D0 = D0 @ M
                Gh[:, :nsp1 + 1, :, :] = (Gh[:, :nsp1 + 1, :, :]
                                          @ M[:, None, :, :])
                last.fill(nsp1)

    le = sums / np.where(t_acc <= 0, 1.0, t_acc)[:, None]
    le.sort(axis=1)
    return le[:, ::-1]                                 # 降序



# ======================================================================
# 1. 单条轨迹(时序图 / 相平面 / 相轨线)
# ======================================================================
def choose_step(dt, t_end, max_steps=20000):
    """确定步长: 显式 dt 优先; 否则按 max_steps 反推, 保证步数不爆"""
    if dt:
        return float(dt)
    t_end = float(t_end)
    if t_end <= 0:
        return 1e-3
    return max(t_end / float(max_steps), 1e-4)


def simulate(system, ic, t_end, n_points=8000, dt=None, max_steps=20000,
             token=None, predictor="trapezoid"):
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
                   token=token, progress_label="分数阶积分",
                   predictor=predictor)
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
                     record_var=None, token=None, predictor="trapezoid"):
    """庞加莱截面(任意 α 均可; α=1 时走第一代 RK4 内核)

    predictor 口径与 engine.simulate 一致, 默认 trapezoid 保持历史行为。
    返回 (vals, info), 与 engine.poincare_section 完全一致。
    """
    return engine.poincare_section(
        system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
        plane_var=plane_var, plane_val=plane_val, direction=direction,
        record_var=record_var, token=token, predictor=predictor)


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
            # 非同阶: Deng-Li-Lu / IMFOS 判据 (Tavazoei & Haeri, Physica D 2008)
            # 用各方程阶数 system.orders 构造增广矩阵, 阈值 π/(2M)。
            from . import incommensurate as _inc
            pt = np.asarray(e["point"], dtype=float)
            J = np.asarray(system.jacobian(0.0, pt[None, :])[0], dtype=float)
            try:
                r = _inc.incommensurate_stability(J, system.orders)
                possible, chaos_txt = _inc.chaos_possible(r["imfos"])
                ft = ("非同阶稳定(吸引)" if r["stable"] else "非同阶不稳定(排斥/鞍)")
                # detail 保持简短: 完整 IMFOS 数据由 format_fractional_equilibria
                # 与 GUI 对话框各自展开, 避免报告里重复两遍
                detail = chaos_txt
                e["imfos"] = r["imfos"]
                e["M"] = r["M"]
                e["ms"] = r["ms"]
                e["margin"] = r["margin"]
                e["min_angle"] = r["min_angle"]
                e["chaos_possible"] = bool(possible)
                e["inc_warn"] = r["warn"]
            except Exception as exc:
                ft, detail = "非同阶(IMFOS 计算失败)", str(exc)
                e["imfos"] = None
            a_star, _ = F.critical_alpha(ev)   # 同阶临界阶数此处仅作参考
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
            if e.get("imfos") is not None:
                lines.append(f"        临界阶数 α* = {e['alpha_star']:.4f}"
                             "  (同阶参考值, 非同阶以 IMFOS 为准)")
            else:
                lines.append(f"        临界阶数 α* = {e['alpha_star']:.4f}"
                             f"  (α < α* 时该点渐近稳定)")
        if e.get("imfos") is not None:
            lines.append(f"        非同阶 IMFOS = {e['imfos']:+.6g}  "
                         f"M={e.get('M')}, m={e.get('ms')}, "
                         f"阈值 π/(2M)={e.get('margin'):.4f}rad")
            lines.append(f"        → {'混沌必要条件满足(可能, 非充分)' if e.get('chaos_possible') else '吸引域内不可能有混沌'}")
            if e.get("inc_warn"):
                lines.append(f"        [注] {e['inc_warn']}")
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
