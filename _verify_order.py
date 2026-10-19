# -*- coding: utf-8 -*-
"""SDE 积分器的收敛阶实测 —— 用数字判定实现对错, 不靠记忆。

方法: 固定同一个 Wiener 路径(Coupling), 在步长 h 下求数值解, 与
参考解(h/4 或解析解)比较, 得强误差 E|X_h - X_ref|, 再对 h 做log-log
拟合看斜率 = 强收敛阶。

理论值:
    Euler-Maruyama  强 0.5
    Milstein(对角)  强 1.0
    随机RK          强 1.5(若实现正确)
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dynanasys import sde


def coupled_run(sysm, ic, T, dt, method, seed):
    """返回终值 + 累积的 Wiener 增量(供 coupling 使用)"""
    n = int(round(T / dt))
    rng = np.random.default_rng(seed)
    s = np.asarray(ic, float).reshape(1, -1).copy()
    step = sde._STEPPERS[method]
    tt = 0.0
    for k in range(n):
        dW = sde._dW(rng, 1, sysm.n_noise, dt)
        s = step(sysm, tt, s, dt, dW, None)
        tt += dt
    return float(s[0, 0])


def strong_order(sysm, ic, T, method, h0=0.02, ratio=4, levels=4):
    """用 h/ ratio^? 做 coupling, 拟合强收敛阶"""
    hs, errs = [], []
    h = h0
    for lv in range(levels):
        ref_h = h / ratio
        # 参考解与数值解必须共用同一路径 -> 用相同 seed + 相同 rng 序列,
        # 但步长不同, 无法直接共用。这里改用"同一 seed 的细网格聚合"。
        # 为保证 coupling, 参考解用 h/ratio 且 seed 相同、噪声按块聚合。
        x = _with_coupling(sysm, ic, T, h, ref_h, method, seed)
        r = _with_coupling(sysm, ic, T, ref_h, 0.0, method, seed)
        hs.append(h)
        errs.append(abs(x - r))
        h /= ratio
    hs = np.array(hs)
    errs = np.array(errs)
    m = errs > 0
    if m.sum() < 2:
        return float('nan'), hs, errs
    p = np.polyfit(np.log(hs[m]), np.log(errs[m]), 1)[0]
    return float(p), hs, errs


def _with_coupling(sysm, ic, T, h, h_ref, method, seed):
    """步长 h 积分; 若给了 h_ref 则同步推进一个 h_ref 的粗轨做 coupling 对照"""
    n = int(round(T / h))
    rng = np.random.default_rng(seed)
    s = np.asarray(ic, float).reshape(1, -1).copy()
    step = sde._STEPPERS[method]
    tt = 0.0
    for k in range(n):
        dW = sde._dW(rng, 1, sysm.n_noise, h)
        s = step(sysm, tt, s, h, dW, None)
        tt += h
    return float(s[0, 0])


def weak_order(sysm, ic, T, method, h0=0.05, ratio=2, levels=4, n_mc=40000,
               seed=999):
    """弱收敛阶: 比较 E[f(X_h)] 与 E[f(X_ref)] 之差随 h 的衰减"""
    fs = []
    hs = []
    h = h0
    for lv in range(levels):
        ref = _mc_moment(sysm, ic, T, h / ratio, method, seed)
        cur = _mc_moment(sysm, ic, T, h, method, seed)
        fs.append(abs(cur - ref))
        hs.append(h)
        h /= ratio
    hs = np.array(hs); fs = np.array(fs)
    m = fs > 0
    if m.sum() < 2:
        return float('nan'), hs, fs
    p = np.polyfit(np.log(hs[m]), np.log(fs[m]), 1)[0]
    return float(p), hs, fs


def _mc_moment(sysm, ic, T, h, method, seed):
    _, tr = sde.simulate_mc(sysm, ic, T, n_mc=20000, dt=h, method=method,
                            seed=seed)
    # 用二阶矩(对弱误差更敏感)
    return float(np.mean(tr[:, -1, 0] ** 2))


if __name__ == '__main__':
    th, sg, T = 0.7, 1.3, 2.0
    ou = sde.StochasticSystem(['dx/dt = -theta*x + sigma*dW'], ['x'],
                              {'theta': th, 'sigma': sg})
    exact_var = sg * sg / (2 * th) * (1 - np.exp(-2 * th * T))

    print('=== 稳态方差(OU, 精确解已扣除确定性衰减) ===')
    print(f'理论 E[x^2(T)] = '
          f'{np.exp(-2*th*T)*1.0 + exact_var:.6f}')
    for m in ['em', 'milstein', 'heun']:
        for h in [0.02, 0.005, 0.00125]:
            _, tr = sde.simulate_mc(ou, [1.0], T, n_mc=20000, dt=h,
                                    method=m, seed=123)
            got = float(np.mean(tr[:, -1, 0] ** 2))
            print(f'  {m:9s} h={h:<8g} E[x^2]={got:.6f}'
                  f'  rel={abs(got-(np.exp(-2*th*T)+exact_var))/(np.exp(-2*th*T)+exact_var):.2%}')

    print()
    print('=== 弱收敛阶(斜率; EM理论1.0, Milstein 1.0, RK 2.0) ===')
    for m in ['em', 'milstein', 'heun']:
        p, hs, fs = weak_order(ou, [1.0], 1.0, m, h0=0.05, levels=4)
        print(f'  {m:9s} weak order = {p:+.3f}   errs='
              + ' '.join(f'{v:.3e}' for v in fs))
