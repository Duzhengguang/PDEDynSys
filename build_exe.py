# -*- coding: utf-8 -*-
"""把 DynAnaSys 打包为独立 exe (PyInstaller)

用法:
    python build_exe.py            # 控制台版(运行时会带一个黑框, 便于看报错)
    python build_exe.py windowed   # 无控制台窗口的纯净 GUI 版(双击即用)

产物: dist/DynAnaSys/ 目录, 连同依赖整体拷贝即可在任意 Windows 机器运行,
      无需安装 Python; 双击 DynAnaSys.exe 启动。

打包后请务必验证一次:
    dist\\DynAnaSys\\DynAnaSys.exe --selftest
它会检查依赖版本 / matplotlib 各后端 / Numba JIT 能否真正编译 /
方程解析 / 积分 / 分岔 / Lyapunov 谱 / PNG+SVG 出图 / 四维投影,
全部 [OK] 且退出码为 0 才算打包成功; 日志写入同目录 selftest.log。
"""
import os
import sys

import PyInstaller.__main__

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOWED = "win" in sys.argv or "windowed" in sys.argv

cmd = [
    "run_gui.py",
    "--name", "DynAnaSys",
    "--onedir",
    "--noconfirm",
    "--log-level", "INFO",
    # numba / llvmlite: 整包收集, 保证 JIT 运行所需的子模块与数据都被带入
    "--collect-all", "numba",
    "--collect-all", "llvmlite",
    # sympy 在运行时按名 import 子模块(如 printing.lambdarepr), 整包收集最稳
    "--collect-all", "sympy",
    # 其它显式隐藏导入
    "--hidden-import", "scipy",
    "--hidden-import", "matplotlib",
    "--hidden-import", "matplotlib.backends.backend_tkagg",
    "--hidden-import", "matplotlib.backends.backend_agg",
    # SVG 等矢量后端在 matplotlib 内是惰性导入, PyInstaller 默认漏收,
    # 必须在打包时显式声明, 否则运行时 .svg 导出会报 ModuleNotFoundError
    "--hidden-import", "matplotlib.backends.backend_svg",
    "--hidden-import", "matplotlib.backends.backend_pdf",
    "--hidden-import", "matplotlib.backends.backend_ps",
    "--hidden-import", "mpl_toolkits.mplot3d",
    "--paths", HERE,
    # 示例系统目录随包发布: 否则打包后文件菜单默认定位的 example 不存在
    "--add-data", "example;example",
]
if WINDOWED:
    cmd.append("--windowed")

if __name__ == "__main__":
    print("PyInstaller 命令:", " ".join(cmd))
    PyInstaller.__main__.run(cmd)
