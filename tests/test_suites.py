# -*- coding: utf-8 -*-
"""数值标定套件 —— 以子进程方式运行 D:/DZG 下的 verify_*.py

与 run_regression.py 等价, 但走 pytest, 获得失败定位 / 并行 / CI 集成。

各套件适用范围由引擎可用性决定 (见 APPLY 映射)。
"""
from __future__ import annotations

import pytest

from conftest import assert_pass, run_suite

# (pytest 用例名, 脚本名, 参数类型, 附加标记)
#   多数脚本接包目录; 部分接版本目录 (如 1.0/dynsys10)
SUITES = [
    ("normalform",   "verify_normalform.py",  "pkg",  None),
    ("codim2",       "verify_codim2.py",      "root", None),
    ("homoclinic",   "verify_homoclinic.py",  "pkg",  None),
    ("continuation", "verify_continuation.py", "root", None),
    ("poincare_ev",  "verify_poincare_event.py", "root", None),
    ("bifmark",      "verify_bifmark.py", "root", None),
        ("sim_token",    "verify_simulate_token.py", "root", None),
    ("b8_metrics",   "verify_b8_metrics.py",  "root", None),
    ("models",       "verify_models.py",      "root", None),
    ("startup_cost", "verify_startup_cost.py", "pkg", None),
    ("pyconsole",    "verify_pyconsole.py",   "pkg",  None),
    ("cjk_font",     "verify_cjk_font.py",    "pkg",  "extra"),
]

# 仅在具备对应引擎的版本上运行
APPLY = {
    "sbifur":{"3.0", "4.0"},
    "fdecont":{"2.0", "3.0", "4.0"},
    "dde":{"4.0"},
    "pdelite":{"4.0"},
    "gui_b56":{"4.0"},
}


def _args(kind, pkg_dir, project_root, version_tag, suffix):
    if kind == "pkg":
        base = [pkg_dir / "dynanasys"]
    else:                                        # root
        base = [pkg_dir]
    if suffix == "extra":                        # cjk_font 需输出图路径
        base.append(project_root / f"_cjk_check_{version_tag.replace('.', '')}.png")
    return base


@pytest.mark.slow
@pytest.mark.parametrize("name,script,kind,suffix", SUITES)
def test_suite(name, script, kind, suffix, pkg_dir, project_root, version_tag):
    args = _args(kind, pkg_dir, project_root, version_tag, suffix)
    proc = run_suite(script, *args)
    assert_pass(proc, name)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,script", [(k, f"verify_{k}.py") for k in APPLY if k != "cont_gui"]
)
def test_conditional_suite(name, script, pkg_dir, version_tag):
    """仅在具备对应引擎的版本上运行, 否则 skip"""
    if version_tag not in APPLY[name]:
        pytest.skip(f"{version_tag} 无 {name} 对应引擎")
    proc = run_suite(script, pkg_dir)
    assert_pass(proc, name)
