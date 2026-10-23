# -*- coding: utf-8 -*-
"""pytest 全局配置 —— DynAnaSys 各版本包内测试

设计要点
--------
DynAnaSys 的验证脚本 (verify_*.py) 历史上都是**顶层执行的 CLI 脚本**:
在 import 阶段就打印结果并 `sys.exit(0/1)`。这种结构无法被 pytest 直接
收集 (pytest 收集阶段触发 SystemExit)。

因此这里采取**子进程包装**策略:
  - verify_*.py 保持原样, 继续可当命令行工具独立运行;
  - pytest 通过 `run_suite()` 以子进程方式调用它们, 断言返回码为 0。

好处: 验证脚本零改动, 既保留 CLI 可用性, 又获得 pytest 的并行、
失败定位、重跑与 CI 集成能力。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------- 路径
PKG_DIR = Path(__file__).resolve().parent.parent   # .../dynsys1X
PKG_PARENT = PKG_DIR.parent# .../dynanasysX.0
PROJECT_ROOT = PKG_PARENT.parent                   # .../D:/DZG
SRC = PKG_DIR / "dynanasys"

# 版本标签: 由目录名推断
_REL = PKG_DIR.name# dynsys10 / 11 / 12 / 13
VERSION_TAG = next(
    (t for t in ("4.0", "3.0", "2.0", "1.0")
     if t in PKG_PARENT.name.replace("\\", "/")),
    "1.0",
)

# 解释器: 优先用能 import tkinter 的系统 Python (GUI 用例需要),
# 其次当前解释器。
def _detect_python() -> str:
    for cand in (
        os.environ.get("DYNASYS_PYTHON"),
        r"C:\Users\LNSZDZG\AppData\Local\Programs\Python\Python314\python.exe",
        sys.executable,
    ):
        if cand and Path(cand).exists():
            return cand
    return sys.executable


PYTHON = _detect_python()


# ---------------------------------------------------------------- 夹具
@pytest.fixture(scope="session")
def pkg_dir() -> Path:
    """被测包根目录 (含 run_gui.py 的那一层)"""
    return PKG_DIR


@pytest.fixture(scope="session")
def src_dir() -> Path:
    """dynanasys/ 引擎目录"""
    return SRC


@pytest.fixture(scope="session")
def version_tag() -> str:
    return VERSION_TAG


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def python_exe() -> str:
    return PYTHON


# ---------------------------------------------------------------- 运行器
def run_suite(script: str, *args, timeout: int = 900,
              cwd: Path | None = None) -> subprocess.CompletedProcess:
    """以子进程运行 D:/DZG 下的验证脚本, 返回 CompletedProcess。

    参数
    ----
    script : 脚本文件名, 如 "verify_homoclinic.py"
    *args  : 传给脚本的位置参数 (通常是包目录)
    """
    script_path = PROJECT_ROOT / script
    if not script_path.exists():
        # 回退: 脚本可能已随测试迁移进包内
        for alt in (PKG_DIR / script, PKG_DIR / "tests" / script):
            if alt.exists():
                script_path = alt
                break
        else:
            # 该套件是 D:/DZG 顶层的**跨八版汇总脚本**, 不随单个仓库发布。
            # 单仓库 CI (GitHub Actions) 检出后必然缺失 —— 此时跳过而非失败,
            # 否则本地全绿而 CI 全红, 质量门禁形同虚设。
            # 本机全量回归仍走: python D:/DZG/run_regression.py (八版并列, 脚本齐全)
            pytest.skip(
                f"{script} 不在本仓库内 (D:/DZG 顶层跨版汇总脚本); "
                f"本机全量回归请运行 python D:/DZG/run_regression.py"
            )
    cmd = [PYTHON, str(script_path), *[str(a) for a in args]]
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout,
        cwd=str(cwd or PKG_DIR),
    )


def assert_pass(proc: subprocess.CompletedProcess, name: str):
    """断言子进程成功, 失败时打印完整输出便于定位"""
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        pytest.fail(
            f"套件 {name} 失败 (returncode={proc.returncode})\n"
            f"---- stdout ----\n{(proc.stdout or '')[-4000:]}\n"
            f"---- stderr ----\n{(proc.stderr or '')[-2000:]}"
        )
    return out


# ---------------------------------------------------------------- 注册夹具
@pytest.fixture
def suite_runner():
    """供各测试模块使用的套件运行器"""
    return run_suite
