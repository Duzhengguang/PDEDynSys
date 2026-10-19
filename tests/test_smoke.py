# -*- coding: utf-8 -*-
"""引擎冒烟用例 (秒级, 每次改动必跑)

与 conftest.py 分开放置: pytest 默认只收集 test_*.py,
定义在 conftest.py 里的函数不会被执行。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))          # conftest 夹具模块
from conftest import PKG_DIR  # noqa: E402

# ---------------------------------------------------------------- 引擎冒烟
@pytest.mark.smoke
def test_engine_importable():
    """引擎包可导入且导出 __version__"""
    import importlib

    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))
    mod = importlib.import_module("dynanasys")
    assert hasattr(mod, "__version__"), "dynanasys 缺少 __version__"
    assert mod.__version__


@pytest.mark.smoke
def test_engine_modules_present():
    """引擎核心模块齐全"""
    import importlib

    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))
    required = ["parser", "engine", "plotting", "runner", "models"]
    missing = []
    for name in required:
        try:
            importlib.import_module(f"dynanasys.{name}")
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{name}: {type(exc).__name__}: {exc}")
    assert not missing, "引擎模块缺失:\n  " + "\n  ".join(missing)


@pytest.mark.smoke
def test_odesystem_parses():
    """最基本链路: 方程字符串 → ODESystem"""
    import importlib

    if str(PKG_DIR) not in sys.path:
        sys.path.insert(0, str(PKG_DIR))
    parser = importlib.import_module("dynanasys.parser")
    sysm = parser.ODESystem(
        ["dx/dt = a*y*z", "dy/dt = b*(x-y)+c*x*z", "dz/dt = d*(1-x*y)"],
        ["x", "y", "z"],
        {"a": 5.0, "b": 1.0, "c": 1.0, "d": 1.0},
    )
    assert sysm.dim == 3, f"维度应为 3, 实际 {sysm.dim}"


