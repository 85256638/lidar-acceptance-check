"""一键启动统一入口：自动检查/安装依赖并拉起图形界面。"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


ROOT = Path(__file__).resolve().parent
REQ_FILE = ROOT / "requirements.txt"
REQUIRED_MODULES = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
]


def _missing_modules() -> list[str]:
    missing = []
    for mod_name, pkg_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_name)
    return missing


def ensure_dependencies() -> None:
    missing = _missing_modules()
    if not missing:
        return

    print("=" * 64)
    print(f"检测到缺少运行依赖：{', '.join(missing)}")
    print("正在自动为您安装（首次运行约需 15~60 秒，仅需安装一次）...")
    print("=" * 64, flush=True)

    # 先确保 pip 存在
    subprocess.run(
        [sys.executable, "-m", "ensurepip", "--upgrade"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )

    # 依次尝试国内高速镜像（清华、阿里云）与官方源，确保国内外网络都能稳装
    install_attempts = [
        (
            "清华镜像源",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-i",
                "https://pypi.tuna.tsinghua.edu.cn/simple",
                "--trusted-host",
                "pypi.tuna.tsinghua.edu.cn",
                "-r",
                str(REQ_FILE),
            ],
        ),
        (
            "阿里云镜像源",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-i",
                "https://mirrors.aliyun.com/pypi/simple/",
                "--trusted-host",
                "mirrors.aliyun.com",
                "-r",
                str(REQ_FILE),
            ],
        ),
        (
            "PyPI 官方源",
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-r",
                str(REQ_FILE),
            ],
        ),
    ]

    last_rc = 1
    for label, cmd in install_attempts:
        print(f"-> 正在通过【{label}】安装依赖...", flush=True)
        res = subprocess.run(cmd, check=False)
        last_rc = res.returncode
        if last_rc == 0 and not _missing_modules():
            print("依赖安装完成！", flush=True)
            return

    still = _missing_modules()
    if still:
        raise RuntimeError(
            f"自动安装依赖失败（仍缺少：{', '.join(still)}，退出码 {last_rc}）。\n"
            "请检查网络连接，或手动在命令行运行：\n"
            f'  "{sys.executable}" -m pip install -r "{REQ_FILE}"'
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="激光雷达来料精度验收工具启动器")
    parser.add_argument("--port", type=int, default=0, help="指定本地监听端口（默认自动选择空闲端口）")
    parser.add_argument("--no-browser", action="store_true", help="仅启动服务，不自动弹出窗口")
    parser.add_argument("--check-only", action="store_true", help="仅检查并补齐依赖后退出")
    args = parser.parse_args()

    try:
        ensure_dependencies()
    except Exception as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        return 1

    if args.check_only:
        print("环境与依赖全部就绪。")
        return 0

    from lidar_check.web_app import launch_gui

    launch_gui(port=args.port or None, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    sys.exit(main())
