"""命令行入口（供自动化批处理或无桌面 Linux 服务器直接调用）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from lidar_check.analyzer import run_multi_lidar_acceptance, run_single_lidar_acceptance
from lidar_check.web_app import _render_standalone_html


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="激光雷达工业测厚来料验收工具（支持单机 90° 自检与多机并排互检）",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("single", help="单机自检模式（无标尺雷达：0° 正放 + 90° 侧躺 + 钢卷尺宽高）")
    s1.add_argument("--warm0", required=True, help="热态 0° 正放点云文件夹或 .pcd 文件")
    s1.add_argument("--roll90", required=True, help="热态 90° 侧躺点云文件夹或 .pcd 文件")
    s1.add_argument("--cold0", default=None, help="（可选）刚通电第 1 分钟 0° 冷态点云路径")
    s1.add_argument("--name", default="待测新雷达", help="设备编号/名称")
    s1.add_argument("--slice-x", type=float, default=9.0, help="钢卷尺测量深度（米，默认 9.0）")
    s1.add_argument("--true-width", type=float, default=None, help="钢卷尺实测通道左右墙净宽（米）")
    s1.add_argument("--true-height", type=float, default=None, help="钢卷尺实测地面到天花板净高（米）")
    s1.add_argument("--out-html", default=None, help="（可选）导出离线 HTML 体检报告路径")
    s1.add_argument("--out-json", default=None, help="（可选）导出 JSON 数据路径")

    s2 = sub.add_parser("multi", help="多机并排互检模式（2~6 台雷达并排同向静拍）")
    s2.add_argument(
        "--unit",
        action="append",
        required=True,
        help="格式为 名称=路径，可重复传入 2~6 次，例如 --unit 标尺机=D:/ref --unit 新机1=D:/u1",
    )
    s2.add_argument("--ref-index", type=int, default=None, help="（可选）指定第几台（从 0 开始）为已知健康标尺机")
    s2.add_argument("--out-html", default=None, help="（可选）导出离线 HTML 体检报告路径")
    s2.add_argument("--out-json", default=None, help="（可选）导出 JSON 数据路径")

    return p.parse_args()


def main() -> int:
    args = _parse_args()
    need_charts = bool(args.out_html)

    def prog(pct: int, msg: str) -> None:
        print(f"[{pct:3d}%] {msg}", flush=True)

    if args.cmd == "single":
        report = run_single_lidar_acceptance(
            warm_0deg_path=args.warm0,
            warm_90roll_path=args.roll90,
            cold_0deg_path=args.cold0,
            lidar_name=args.name,
            slice_x_m=args.slice_x,
            true_width_m=args.true_width,
            true_height_m=args.true_height,
            progress_cb=prog,
            generate_charts=need_charts,
        )
    else:
        units = []
        for idx, spec in enumerate(args.unit):
            if "=" in spec:
                name, path = spec.split("=", 1)
            else:
                name, path = f"雷达{idx + 1}", spec
            units.append((name.strip(), path.strip()))
        report = run_multi_lidar_acceptance(
            units=units,
            reference_index=args.ref_index,
            progress_cb=prog,
            generate_charts=need_charts,
        )

    print("\n" + report.supplier_text + "\n")

    if args.out_html:
        out_p = Path(args.out_html)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_render_standalone_html(report), encoding="utf-8")
        print(f"已导出离线 HTML 报告：{out_p}")

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_json_dict()
        payload.pop("charts", None)
        out_j.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已导出 JSON 报告：{out_j}")

    return 0 if report.overall_grade in ("EXCELLENT", "ACCEPTABLE") else 2


if __name__ == "__main__":
    sys.exit(main())
