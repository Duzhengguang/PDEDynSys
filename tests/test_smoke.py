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


# ---------------------------------------------------------------- 静态防护
@pytest.mark.smoke
def test_no_name_collision():
    """run_gui.py 不得有同名方法重复定义 / 控件跨面板写入

    这类冲突**编译期无警告**(Python 后定义覆盖先定义),
    只会表现为"某个面板莫名其妙失效", 历史上真出过事故。
    """
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from conftest import PYTHON, PROJECT_ROOT
    script = PROJECT_ROOT / "verify_no_name_collision.py"
    if not script.exists():
        pytest.skip("verify_no_name_collision.py 不在项目根")
    p = subprocess.run([PYTHON, str(script), "--all"],
                       capture_output=True, text=True, timeout=180)
    assert "ALL PASS" in (p.stdout or ""), (
        "检测到命名冲突:\n" + (p.stdout or "")[-2500:])


@pytest.mark.smoke
def test_cross_version_consistency():
    """四版引擎文件一致性(整文件复制的模块必须字节相同)"""
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from conftest import PYTHON, PROJECT_ROOT
    script = PROJECT_ROOT / "verify_cross_version.py"
    if not script.exists():
        pytest.skip("verify_cross_version.py 不在项目根")
    p = subprocess.run([PYTHON, str(script)],
                       capture_output=True, text=True, timeout=180)
    assert "ALL PASS" in (p.stdout or ""), (
        "跨版引擎不一致:\n" + (p.stdout or "")[-2500:])
