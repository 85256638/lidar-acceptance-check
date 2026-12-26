"""激光雷达来料验收主分析引擎。

支持两种模式：
1. 单机自检模式（无标尺雷达，最常用）：
   - 01_cold_0deg（可选，冷机基线） + 02_warm_0deg（必选，热机正放） + 03_warm_90roll（必选，热机侧躺90°）
   - 选填：在指定深度（如 9 m）用钢卷尺量出的通道净宽 / 净高
2. 多机并排互检模式（有标尺雷达，或 2~6 台新机同向并排静拍互测）：
   - 自动两两配准并计算三维形变矩阵，N >= 3 台时可自动锁定问题单机。

判定门槛按 10~15 米测距、4 米级工业目标的静态毫米级测量需求标定：
- 优质（可放主基准位）：形变 <= 0.5 mm/m，噪点 <= 12 mm，弯曲 <= 3 mm，热漂 <= 2 mm，回波 >= 99.5%
- 合格（建议放侧视辅位）：形变 <= 1.0 mm/m，噪点 <= 15 mm，弯曲 <= 5 mm，热漂 <= 4 mm，回波 >= 98.5%
- 不合格（建议退换）：任意核心项突破拒收红线
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import CorridorSliceReport, FrontWallReport, analyze_corridor_slice, analyze_front_wall
from .pcd_io import LoadedCloud, load_cloud_source
from .registration import (
    AlignmentResult,
    align_and_measure_strain,
    detect_canonical_rotation,
    prepare_reference_cloud,
    rot_x,
    rot_z,
    transform_points,
)


ProgressFn = Callable[[int, str], None]


@dataclass
class CheckItem:
    """单条体检指标项。"""

    key: str
    title: str
    status: str  # "EXCELLENT" | "ACCEPTABLE" | "FAIL" | "SKIP" | "WARN"
    value_text: str
    threshold_text: str
    plain_explanation: str
    raw_value: Optional[float] = None


@dataclass
class AcceptanceReport:
    """完整体检报告对象。"""

    mode: str  # "single" | "multi"
    lidar_name: str
    created_at: str
    overall_grade: str  # "EXCELLENT" | "ACCEPTABLE" | "FAIL" | "INCOMPLETE"
    overall_title: str
    overall_summary: str
    recommendation: str
    coord_note: str
    items: List[CheckItem] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    details: Dict = field(default_factory=dict)
    supplier_text: str = ""  # 可直接复制发微信/邮件给供应商的纯文本报告
    charts: Dict[str, str] = field(default_factory=dict)  # 图名 -> base64 PNG data URI

    def to_json_dict(self) -> dict:
        return {
            "mode": self.mode,
            "lidar_name": self.lidar_name,
            "created_at": self.created_at,
            "overall_grade": self.overall_grade,
            "overall_title": self.overall_title,
            "overall_summary": self.overall_summary,
            "recommendation": self.recommendation,
            "coord_note": self.coord_note,
            "warnings": self.warnings,
            "items": [
                {
                    "key": it.key,
                    "title": it.title,
                    "status": it.status,
                    "value_text": it.value_text,
                    "threshold_text": it.threshold_text,
                    "plain_explanation": it.plain_explanation,
                    "raw_value": it.raw_value,
                }
                for it in self.items
            ],
            "details": self.details,
            "supplier_text": self.supplier_text,
            "charts": self.charts,
        }


def _grade_metric(val: float, good_max: float, accept_max: float) -> str:
    v = abs(val)
    if v <= good_max:
        return "EXCELLENT"
    if v <= accept_max:
        return "ACCEPTABLE"
    return "FAIL"


def _grade_min_metric(val: float, good_min: float, accept_min: float) -> str:
    if val >= good_min:
        return "EXCELLENT"
    if val >= accept_min:
        return "ACCEPTABLE"
    return "FAIL"


def _summarize_overall(items: List[CheckItem], warnings: List[str]) -> Tuple[str, str, str, str]:
    statuses = [it.status for it in items if it.status not in ("SKIP",)]
    if not statuses:
        return (
            "INCOMPLETE",
            "数据不足，无法给出结论",
            "未完成有效检测项，请检查输入点云文件夹。",
            "请按界面教程补全点云后重新测试。",
        )
    if "FAIL" in statuses:
        failed_names = "、".join(it.title for it in items if it.status == "FAIL")
        return (
            "FAIL",
            "不合格 · 建议退换货",
            f"检测到关键指标超标：{failed_names}。此类偏差在 12 米外测 4 米级目标会被明显放大，直接上机将导致数毫米至十几毫米的系统测量误差。",
            "建议不要投入正式测厚工位，直接复制下方核验结论联系供应商换货。",
        )
    if "WARN" in statuses:
        warn_names = "、".join(it.title for it in items if it.status == "WARN")
        return (
            "INCOMPLETE",
            "采集步骤有异常 · 建议重拍复核",
            f"部分项目未满足有效测试前提（{warn_names}），当前不能放心放行。",
            "请按提示修正摆放或重拍对应步骤后再验一次。",
        )
    if "ACCEPTABLE" in statuses:
        mid_names = "、".join(it.title for it in items if it.status == "ACCEPTABLE")
        return (
            "ACCEPTABLE",
            "合格 · 建议放侧视辅位",
            f"全部项目均在拒收红线以内，但个别指标处于中等区间（{mid_names}）。",
            "可用于普通侧视补盲或辅助安装位；核心主基准位建议优先留给全优机器。",
        )
    return (
        "EXCELLENT",
        "优质 · 可直接放主基准位",
        "三维几何畸变、平墙噪点/弯曲度、热漂移与回波质量全部达到优质标准，换算到 4 米级大目标系统误差预计低于 2 mm。",
        "可放心入库，优先用于核心主基准位，或作为后续验收的“标尺参照机”。",
    )


def _build_supplier_text(report: AcceptanceReport) -> str:
    """生成无 Markdown 符号、可直接复制发微信/邮件的纯文本核验单。"""
    lines = [
        f"【激光雷达来料精度核验报告】",
        f"设备编号/名称：{report.lidar_name}",
        f"检测时间：{report.created_at}",
        f"检测模式：{'单机自检（90度侧翻+室内实测）' if report.mode == 'single' else '多机并排一致性互检'}",
        f"综合结论：{report.overall_title}",
        "",
        "各项实测结果：",
    ]
    status_cn = {
        "EXCELLENT": "优质",
        "ACCEPTABLE": "合格",
        "FAIL": "超标(不合格)",
        "WARN": "需复核",
        "SKIP": "未测",
    }
    for idx, it in enumerate(report.items, start=1):
        lines.append(
            f"{idx}. {it.title}：{it.value_text}（判定：{status_cn.get(it.status, it.status)}；合格线：{it.threshold_text}）"
        )
    if report.warnings:
        lines.append("")
        lines.append("注意事项：")
        for w in report.warnings:
            lines.append(f"   - {w}")
    lines.append("")
    lines.append(f"处理建议：{report.recommendation}")
    return "\n".join(lines)


def run_single_lidar_acceptance(
    warm_0deg_path: str | Path,
    warm_90roll_path: str | Path,
    cold_0deg_path: Optional[str | Path] = None,
    lidar_name: str = "待测新雷达",
    slice_x_m: float = 9.0,
    true_width_m: Optional[float] = None,
    true_height_m: Optional[float] = None,
    progress_cb: Optional[ProgressFn] = None,
    generate_charts: bool = True,
) -> AcceptanceReport:
    """执行无标尺雷达的完整单机自检流程。"""

    def emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    emit(5, "正在读取热态 0° 正放点云...")
    c_warm0 = load_cloud_source(warm_0deg_path)
    if len(c_warm0.points) < 1000:
        raise ValueError(f"02_warm_0deg 有效点云过少（仅 {len(c_warm0.points)} 点），请检查采集是否正常。")

    emit(15, "正在读取热态 90° 侧躺点云...")
    c_roll90 = load_cloud_source(warm_90roll_path)
    if len(c_roll90.points) < 1000:
        raise ValueError(f"03_warm_90roll 有效点云过少（仅 {len(c_roll90.points)} 点），请检查采集是否正常。")

    c_cold0: Optional[LoadedCloud] = None
    if cold_0deg_path is not None and str(cold_0deg_path).strip():
        emit(22, "正在读取刚通电 0° 冷态点云...")
        c_cold0 = load_cloud_source(cold_0deg_path)

    # 自动识别雷达坐标系主轴，统一转到 +X 朝前、+Z 朝上
    R_canon, coord_note = detect_canonical_rotation(c_warm0.points)
    pts_warm0 = c_warm0.points @ R_canon.T
    pts_roll90 = c_roll90.points @ R_canon.T
    pts_cold0 = (c_cold0.points @ R_canon.T) if (c_cold0 is not None and len(c_cold0.points) > 0) else None

    items: List[CheckItem] = []
    warnings: List[str] = []

    # 1. 有效回波率检查
    clouds_for_ratio = [c_warm0, c_roll90] + ([c_cold0] if c_cold0 is not None else [])
    min_ratio = min(c.valid_ratio for c in clouds_for_ratio)
    ratio_pct = min_ratio * 100.0
    items.append(
        CheckItem(
            key="return_ratio",
            title="原始点云有效回波率",
            status=_grade_min_metric(ratio_pct, good_min=99.5, accept_min=98.5),
            value_text=f"{ratio_pct:.2f}%（{c_warm0.valid_count:,} / {c_warm0.raw_count:,} 点）",
            threshold_text="优质 >= 99.5% · 拒收 < 98.5%",
            plain_explanation="检查激光发射和接收是否虚弱丢点。现场健康雷达通常在 99.7% 以上。",
            raw_value=ratio_pct,
        )
    )

    emit(32, "正在构建参考点云法线与空间索引...")
    ref_pack = prepare_reference_cloud(pts_warm0)

    # 2. 90° 侧躺自检（核心：抓斜拉歪斜 E_yz、长宽比失真 E_yy-E_zz、深浅歪斜 E_xy/E_xz）
    emit(45, "正在执行 0° 正放 vs 90° 侧躺自动精配准与三维形变测算...")
    roll_inits = [
        ("+90° 侧翻", rot_x(90.0)),
        ("-90° 侧翻", rot_x(-90.0)),
        ("0° 未翻检查", np.eye(4)),
    ]
    roll_res = align_and_measure_strain(pts_roll90, ref_pack, roll_inits, compute_strain=True)

    abs_roll = abs(roll_res.roll_deg)
    roll_valid = (60.0 <= abs_roll <= 120.0) and (roll_res.fitness >= 0.45) and (roll_res.strain_mm_per_m is not None)

    single_eyz = None
    single_aspect = None
    single_depth_skew = None
    max_roll_strain = None

    if not (60.0 <= abs_roll <= 120.0):
        warnings.append(
            f"第 3 步侧躺检测到的绕镜头轴转角为 {roll_res.roll_deg:+.1f}°（不在 90°±30° 范围内），"
            "疑似未绕视线轴侧躺转 90°（请像拧旋钮一样把雷达侧立，不要水平左右转头）。"
        )
        items.append(
            CheckItem(
                key="roll_strain",
                title="90° 侧躺三维歪斜与长宽比自检",
                status="WARN",
                value_text=f"实测侧翻角仅 {roll_res.roll_deg:+.1f}°（未完成 90° 侧躺）",
                threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                plain_explanation="必须把雷达绕镜头朝向侧躺转 90° 才能把歪斜误差放大 2 倍检出；当前角度不对，请重拍第 3 步。",
            )
        )
    elif roll_res.fitness < 0.45 or roll_res.strain_mm_per_m is None:
        warnings.append(
            f"0° 与 90° 两组点云重合率偏低（fitness={roll_res.fitness:.2f}），可能侧躺时镜头偏离了原来的墙角/走廊，请保持大致朝向一致重拍。"
        )
        items.append(
            CheckItem(
                key="roll_strain",
                title="90° 侧躺三维歪斜与长宽比自检",
                status="WARN",
                value_text=f"两帧重合率过低（{roll_res.fitness * 100:.1f}%）",
                threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                plain_explanation="侧躺 90° 后两帧看到的公共墙面太少，建议对准有立体墙角/柱子的室内场景重拍。",
            )
        )
    else:
        E = roll_res.strain_mm_per_m
        # 物理折算回单机真实形变：
        # 90° 滚转下 ΔE_yz = 2 * E_yz；Δ(E_yy - E_zz) = 2 * (E_yy - E_zz)；||(ΔE_xy, ΔE_xz)|| = sqrt(2) * ||(E_xy, E_xz)||
        single_eyz = float(E[1, 2] * 0.5)
        single_aspect = float((E[1, 1] - E[2, 2]) * 0.5)
        single_depth_skew = float(math.hypot(E[0, 1], E[0, 2]) / math.sqrt(2.0))
        max_roll_strain = max(abs(single_eyz), abs(single_aspect), abs(single_depth_skew))

        items.append(
            CheckItem(
                key="roll_strain",
                title="画面歪斜与长宽比自检（90°侧躺）",
                status=_grade_metric(max_roll_strain, good_max=0.5, accept_max=1.0),
                value_text=(
                    f"最大 {max_roll_strain:.2f} mm/m"
                    f"（斜拉歪斜 {single_eyz:+.2f}，长宽比差 {single_aspect:+.2f}，深浅歪斜 {single_depth_skew:.2f}）"
                ),
                threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                plain_explanation=(
                    "把雷达侧躺 90° 对比，专抓镜头“拉斜/压扁”的哈哈镜毛病（存在光学公差的问题个体常高达 1.3~3.2 mm/m）。"
                    f"本次实测侧翻 {roll_res.roll_deg:+.1f}°，重合率 {roll_res.fitness * 100:.1f}%。"
                ),
                raw_value=max_roll_strain,
            )
        )

    # 3. 30 分钟通电热漂移测试（可选）
    thermal_res: Optional[AlignmentResult] = None
    if pts_cold0 is not None and len(pts_cold0) >= 1000:
        emit(62, "正在测算刚通电 vs 30 分钟热机漂移...")
        thermal_res = align_and_measure_strain(
            pts_cold0,
            ref_pack,
            [("0° 原位", np.eye(4))],
            compute_strain=False,
        )
        drift_dist = thermal_res.translation_mm
        drift_ang = thermal_res.rotation_deg
        st_d = _grade_metric(drift_dist, good_max=2.0, accept_max=4.0)
        st_a = _grade_metric(drift_ang, good_max=0.025, accept_max=0.05)
        rank = {"EXCELLENT": 0, "ACCEPTABLE": 1, "FAIL": 2}
        st_th = st_d if rank[st_d] >= rank[st_a] else st_a
        items.append(
            CheckItem(
                key="thermal_drift",
                title="通电预热漂移（冷机 vs 热机）",
                status=st_th,
                value_text=f"位移 {drift_dist:.2f} mm，转角 {drift_ang:.3f}°（前视深度飘 {thermal_res.translation_vec_mm[0]:+.2f} mm）",
                threshold_text="优质 <= 2 mm 且 <= 0.025° · 拒收 > 4 mm 或 > 0.05°",
                plain_explanation="检验雷达通电发热 30 分钟后测距和姿态会不会自己慢慢飘走（期间三脚架须完全不动）。",
                raw_value=drift_dist,
            )
        )
    else:
        items.append(
            CheckItem(
                key="thermal_drift",
                title="通电预热漂移（冷机 vs 热机）",
                status="SKIP",
                value_text="未提供冷态点云（已跳过）",
                threshold_text="优质 <= 2 mm · 拒收 > 4 mm",
                plain_explanation="若需测热稳定性，可补录刚通电第 1 分钟与 30 分钟后的两组静止点云。",
            )
        )

    # 4. 尽头平墙噪点厚度与 4 米弯曲度
    emit(72, "正在自动检测远处正面平墙噪点与弯曲度...")
    wall_rep: FrontWallReport = analyze_front_wall(pts_warm0)
    if wall_rep.found:
        items.append(
            CheckItem(
                key="wall_noise",
                title="平墙噪点厚度（测距细腻度）",
                status=_grade_metric(wall_rep.rms_mm, good_max=12.0, accept_max=15.0),
                value_text=f"RMS {wall_rep.rms_mm:.2f} mm（墙距 {wall_rep.distance_m:.1f} m，区域 {wall_rep.width_m:.1f}×{wall_rep.height_m:.1f} m）",
                threshold_text="优质 <= 12 mm · 拒收 > 15 mm",
                plain_explanation="点云打在平墙上越薄越干净，健康固态激光雷达在 12~15 米处实测通常约 9~11 mm。",
                raw_value=wall_rep.rms_mm,
            )
        )
        items.append(
            CheckItem(
                key="wall_bow",
                title="4 米平墙弯曲度（防平墙变碗面）",
                status=_grade_metric(wall_rep.bow_mm, good_max=3.0, accept_max=5.0),
                value_text=f"弯曲峰谷差 {wall_rep.bow_mm:.2f} mm",
                threshold_text="优质 <= 3 mm · 拒收 > 5 mm",
                plain_explanation="检查本应笔直的大墙在点云里有没有中间鼓包或两边翘起，防止被测物体弧度失真。",
                raw_value=wall_rep.bow_mm,
            )
        )
    else:
        warnings.append(f"平墙检测未命中：{wall_rep.message}")
        items.append(
            CheckItem(
                key="wall_noise",
                title="平墙噪点与弯曲度",
                status="SKIP",
                value_text="未在 5~25 m 内找到明显正面平墙",
                threshold_text="噪点 <= 12 mm · 弯曲 <= 3 mm",
                plain_explanation=wall_rep.message,
            )
        )

    # 5. 通道切片左右墙宽 / 地顶高 对比钢卷尺（抓等比例整体放大/缩小）
    emit(82, "正在分析通道截面宽高（对比钢卷尺实测）...")
    slice_rep: CorridorSliceReport = analyze_corridor_slice(
        pts_warm0,
        slice_x_m=slice_x_m,
        true_width_m=true_width_m,
        true_height_m=true_height_m,
    )

    if true_width_m is not None and true_width_m > 0.5:
        w = slice_rep.width
        if w.found and w.scale_mm_per_m is not None and w.diff_mm is not None:
            items.append(
                CheckItem(
                    key="tape_width",
                    title="水平整体缩放（左右墙宽 vs 钢卷尺）",
                    status=_grade_metric(w.scale_mm_per_m, good_max=0.5, accept_max=1.0),
                    value_text=(
                        f"缩放 {w.scale_mm_per_m:+.2f} mm/m"
                        f"（点云 {w.measured_m:.4f} m vs 卷尺 {true_width_m:.4f} m，差 {w.diff_mm:+.1f} mm）"
                    ),
                    threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                    plain_explanation=(
                        f"在距离雷达 {slice_x_m:.1f} m 处用几千个点拟合左右两墙净距，与钢卷尺真值直接比对，"
                        "彻底堵住“横竖一起等比例放大”的漏网之鱼。"
                    ),
                    raw_value=w.scale_mm_per_m,
                )
            )
        else:
            warnings.append(f"宽度对比跳过：{w.message}")
            items.append(
                CheckItem(
                    key="tape_width",
                    title="水平整体缩放（左右墙宽 vs 钢卷尺）",
                    status="WARN",
                    value_text=f"未能在 {slice_x_m:.1f} m 处拟合出左右双墙",
                    threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                    plain_explanation=w.message + "。可微调“卷尺测量深度（米）”使其落在墙面平整段。",
                )
            )
    else:
        hint = (
            f"点云自动量得 {slice_x_m:.1f} m 处宽 {slice_rep.width.measured_m:.3f} m（未填卷尺值，未判分）"
            if slice_rep.width.found
            else "未填钢卷尺净宽（建议补充以兜底等比例缩放）"
        )
        items.append(
            CheckItem(
                key="tape_width",
                title="水平整体缩放（左右墙宽 vs 钢卷尺）",
                status="SKIP",
                value_text=hint,
                threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                plain_explanation="填入该处钢卷尺实测通道净宽，即可检查雷达是否把整个世界等比例放大或缩小。",
            )
        )

    if true_height_m is not None and true_height_m > 0.5:
        h = slice_rep.height
        if h.found and h.scale_mm_per_m is not None and h.diff_mm is not None:
            items.append(
                CheckItem(
                    key="tape_height",
                    title="竖直整体缩放（地面到顶 vs 钢卷尺）",
                    status=_grade_metric(h.scale_mm_per_m, good_max=0.5, accept_max=1.0),
                    value_text=(
                        f"缩放 {h.scale_mm_per_m:+.2f} mm/m"
                        f"（点云 {h.measured_m:.4f} m vs 卷尺 {true_height_m:.4f} m，差 {h.diff_mm:+.1f} mm）"
                    ),
                    threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                    plain_explanation=f"在距离雷达 {slice_x_m:.1f} m 处拟合地面到天花板净高，与钢卷尺对比检查竖直方向拉伸。",
                    raw_value=h.scale_mm_per_m,
                )
            )
        else:
            warnings.append(f"高度对比跳过：{h.message}")
            items.append(
                CheckItem(
                    key="tape_height",
                    title="竖直整体缩放（地面到顶 vs 钢卷尺）",
                    status="WARN",
                    value_text=f"未能在 {slice_x_m:.1f} m 处拟合出地面与天花板",
                    threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                    plain_explanation=h.message,
                )
            )
    else:
        hint = (
            f"点云自动量得 {slice_x_m:.1f} m 处高 {slice_rep.height.measured_m:.3f} m（未填卷尺值，未判分）"
            if slice_rep.height.found
            else "未填钢卷尺净高（选填）"
        )
        items.append(
            CheckItem(
                key="tape_height",
                title="竖直整体缩放（地面到顶 vs 钢卷尺）",
                status="SKIP",
                value_text=hint,
                threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                plain_explanation="若场地有平整天花板，填入地面到顶的卷尺实测高度可加测一道竖直缩放双保险。",
            )
        )

    grade, title, summary, rec = _summarize_overall(items, warnings)
    report = AcceptanceReport(
        mode="single",
        lidar_name=lidar_name.strip() or "待测新雷达",
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        overall_grade=grade,
        overall_title=title,
        overall_summary=summary,
        recommendation=rec,
        coord_note=coord_note,
        items=items,
        warnings=warnings,
        details={
            "roll_deg": round(roll_res.roll_deg, 2),
            "roll_fitness": round(roll_res.fitness, 4),
            "roll_rmse_mm": round(roll_res.inlier_rmse_mm, 2),
            "roll_rms_before_affine_mm": round(roll_res.rms_before_affine_mm, 2),
            "roll_rms_after_affine_mm": round(roll_res.rms_after_affine_mm, 2),
            "single_eyz_mm_per_m": None if single_eyz is None else round(single_eyz, 3),
            "single_aspect_mm_per_m": None if single_aspect is None else round(single_aspect, 3),
            "single_depth_skew_mm_per_m": None if single_depth_skew is None else round(single_depth_skew, 3),
            "wall_distance_m": round(wall_rep.distance_m, 3) if wall_rep.found else None,
            "wall_rms_mm": round(wall_rep.rms_mm, 2) if wall_rep.found else None,
            "wall_bow_mm": round(wall_rep.bow_mm, 2) if wall_rep.found else None,
            "slice_x_m": slice_x_m,
            "slice_width_measured_m": round(slice_rep.width.measured_m, 4) if slice_rep.width.found else None,
            "slice_height_measured_m": round(slice_rep.height.measured_m, 4) if slice_rep.height.found else None,
            "thermal_drift_mm": round(thermal_res.translation_mm, 2) if thermal_res is not None else None,
            "thermal_rot_deg": round(thermal_res.rotation_deg, 4) if thermal_res is not None else None,
        },
    )
    report.supplier_text = _build_supplier_text(report)

    if generate_charts:
        emit(90, "正在生成高清诊断可视化图表...")
        from .visualizer import render_single_mode_charts

        pts_roll_aligned = transform_points(pts_roll90, roll_res.transform)
        report.charts = render_single_mode_charts(
            pts_warm0=pts_warm0,
            pts_roll_aligned=pts_roll_aligned,
            roll_res=roll_res,
            wall_rep=wall_rep,
            slice_rep=slice_rep,
            thermal_res=thermal_res,
        )

    emit(100, "体检完成！")
    return report


def run_multi_lidar_acceptance(
    units: Sequence[Tuple[str, str | Path]],
    reference_index: Optional[int] = None,
    progress_cb: Optional[ProgressFn] = None,
    generate_charts: bool = True,
) -> AcceptanceReport:
    """多机并排互检模式：支持 1 台标尺雷达 + N 台新机，或 2~6 台新机无标尺两两互测。"""

    def emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    if len(units) < 2:
        raise ValueError("多机互检至少需要提供 2 台雷达的点云。")
    if len(units) > 6:
        raise ValueError("单次多机互检最多支持 6 台雷达。")

    emit(5, f"正在读取 {len(units)} 台雷达点云...")
    names: List[str] = []
    loaded: List[LoadedCloud] = []
    pts_list: List[np.ndarray] = []
    coord_note = ""

    for idx, (uname, path) in enumerate(units):
        lbl = (uname or "").strip() or f"雷达{idx + 1}"
        lc = load_cloud_source(path)
        if len(lc.points) < 1000:
            raise ValueError(f"【{lbl}】有效点云过少（仅 {len(lc.points)} 点），请检查采集文件。")
        R_c, note = detect_canonical_rotation(lc.points)
        if idx == 0:
            coord_note = note
        names.append(lbl)
        loaded.append(lc)
        pts_list.append(lc.points @ R_c.T)

    n = len(names)
    emit(20, "正在准备各机点云空间索引...")
    ref_packs = [prepare_reference_cloud(p) for p in pts_list]

    # 两两配准（并排摆放，默认 0° 及 ±18° 偏航角容错初值）
    inits = [("同向 0°", np.eye(4)), ("偏航 +18°", rot_z(18.0)), ("偏航 -18°", rot_z(-18.0))]
    strain_max_mat = np.zeros((n, n), dtype=np.float64)
    pair_records: List[dict] = []

    total_pairs = n * (n - 1) // 2
    done_pairs = 0

    for i in range(n):
        for j in range(i + 1, n):
            done_pairs += 1
            pct = 25 + int(55 * done_pairs / max(total_pairs, 1))
            emit(pct, f"正在比对【{names[i]}】vs【{names[j]}】({done_pairs}/{total_pairs})...")
            res = align_and_measure_strain(pts_list[j], ref_packs[i], inits, compute_strain=True)
            if res.strain_mm_per_m is not None and res.fitness >= 0.35:
                E = res.strain_mm_per_m
                m_val = float(np.max(np.abs(E)))
                eyy = float(E[1, 1])
                ezz = float(E[2, 2])
                eyz = float(E[1, 2])
            else:
                m_val = float("nan")
                eyy = ezz = eyz = float("nan")

            strain_max_mat[i, j] = m_val
            strain_max_mat[j, i] = m_val
            pair_records.append(
                {
                    "a": names[i],
                    "b": names[j],
                    "i": i,
                    "j": j,
                    "fitness": round(res.fitness, 4),
                    "rmse_mm": round(res.inlier_rmse_mm, 2),
                    "max_strain_mm_per_m": None if math.isnan(m_val) else round(m_val, 3),
                    "eyy": None if math.isnan(eyy) else round(eyy, 3),
                    "ezz": None if math.isnan(ezz) else round(ezz, 3),
                    "eyz": None if math.isnan(eyz) else round(eyz, 3),
                }
            )

    items: List[CheckItem] = []
    warnings: List[str] = []

    # 逐台回波率检查
    for idx, (lbl, lc) in enumerate(zip(names, loaded)):
        ratio_pct = lc.valid_ratio * 100.0
        if ratio_pct < 98.5:
            warnings.append(f"【{lbl}】有效回波率仅 {ratio_pct:.2f}%，低于 98.5% 警戒线。")

    # 若指定了标尺雷达：每台待测机直接对标标尺机
    suspect_units: List[str] = []
    if reference_index is not None and 0 <= reference_index < n:
        ref_name = names[reference_index]
        for j in range(n):
            if j == reference_index:
                continue
            val = strain_max_mat[reference_index, j]
            rec = next(r for r in pair_records if {r["i"], r["j"]} == {reference_index, j})
            if math.isnan(val):
                items.append(
                    CheckItem(
                        key=f"unit_{j}",
                        title=f"【{names[j]}】对标标尺机【{ref_name}】",
                        status="WARN",
                        value_text=f"两机视野重合度过低（{rec['fitness'] * 100:.1f}%）",
                        threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                        plain_explanation="请确认两台雷达并排朝向同一立体场景（10~15 m）后重测。",
                    )
                )
            else:
                st = _grade_metric(val, good_max=0.5, accept_max=1.0)
                if st == "FAIL":
                    suspect_units.append(names[j])
                items.append(
                    CheckItem(
                        key=f"unit_{j}",
                        title=f"【{names[j]}】对标标尺机【{ref_name}】",
                        status=st,
                        value_text=(
                            f"最大形变 {val:.2f} mm/m"
                            f"（拉伸 Y={rec['eyy']:+.2f}, Z={rec['ezz']:+.2f}, 歪斜 YZ={rec['eyz']:+.2f}）"
                        ),
                        threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                        plain_explanation=f"相对已知健康标尺机【{ref_name}】的三维变形测量，对齐重合率 {rec['fitness'] * 100:.1f}%。",
                        raw_value=val,
                    )
                )
    else:
        # 无指定标尺：逐对列出，并在 N>=3 时通过中位数一致性自动揪出离群坏机
        for rec in pair_records:
            val = rec["max_strain_mm_per_m"]
            if val is None:
                items.append(
                    CheckItem(
                        key=f"pair_{rec['i']}_{rec['j']}",
                        title=f"【{rec['a']}】vs【{rec['b']}】一致性",
                        status="WARN",
                        value_text=f"重合率过低（{rec['fitness'] * 100:.1f}%）",
                        threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                        plain_explanation="两机视野重叠不足，请确保并排同向拍摄。",
                    )
                )
            else:
                items.append(
                    CheckItem(
                        key=f"pair_{rec['i']}_{rec['j']}",
                        title=f"【{rec['a']}】vs【{rec['b']}】一致性",
                        status=_grade_metric(val, good_max=0.5, accept_max=1.0),
                        value_text=f"最大形变差 {val:.2f} mm/m（Y={rec['eyy']:+.2f}, Z={rec['ezz']:+.2f}, YZ={rec['eyz']:+.2f}）",
                        threshold_text="优质 <= 0.5 mm/m · 拒收 > 1.0 mm/m",
                        plain_explanation=f"两台雷达同时看同一场景的几何差异，重合率 {rec['fitness'] * 100:.1f}%、刚性 RMS {rec['rmse_mm']:.1f} mm。",
                        raw_value=val,
                    )
                )

        if n >= 3:
            # 统计每台机器有多少“互相一致（<= 1.0 mm/m）”的同伴；
            # 若存在一致健康群（max_good >= 1），则与所有人都不一致（good==0）或明显掉队的个体即锁定为问题单机
            good_peers = []
            for i in range(n):
                cnt = sum(
                    1
                    for j in range(n)
                    if j != i and not math.isnan(strain_max_mat[i, j]) and strain_max_mat[i, j] <= 1.0
                )
                good_peers.append(cnt)
            max_good = max(good_peers) if good_peers else 0
            if max_good >= 1:
                for i in range(n):
                    if good_peers[i] == 0 or (max_good >= 2 and good_peers[i] * 2 < max_good):
                        suspect_units.append(names[i])
                if suspect_units:
                    warnings.append(
                        f"三机以上交叉比对已自动锁定异常个体：{'、'.join(suspect_units)}（它与其余雷达差异均超标，而其余雷达彼此一致）。"
                    )
            else:
                warnings.append("所有两两比对均超过 1.0 mm/m，未能形成健康一致群，建议切到【单机自检】逐台排查。")
        elif n == 2 and not math.isnan(strain_max_mat[0, 1]) and strain_max_mat[0, 1] > 1.0:
            warnings.append(
                f"当前只有 2 台雷达互测且差值超标（{strain_max_mat[0, 1]:.2f} mm/m），说明至少有 1 台存在畸变；"
                "建议切到【单机自检】分别对这两台做一次 90° 侧躺，即可立刻锁定哪台有问题。"
            )

    grade, title, summary, rec = _summarize_overall(items, warnings)
    if suspect_units:
        summary = f"已定位超标个体：{'、'.join(suspect_units)}。{summary}"

    report = AcceptanceReport(
        mode="multi",
        lidar_name=" / ".join(names),
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        overall_grade=grade,
        overall_title=title,
        overall_summary=summary,
        recommendation=rec,
        coord_note=coord_note,
        items=items,
        warnings=warnings,
        details={
            "unit_names": names,
            "reference_index": reference_index,
            "suspect_units": suspect_units,
            "pairs": pair_records,
            "return_ratios_pct": {lbl: round(lc.valid_ratio * 100.0, 2) for lbl, lc in zip(names, loaded)},
        },
    )
    report.supplier_text = _build_supplier_text(report)

    if generate_charts:
        emit(88, "正在绘制多机一致性矩阵图...")
        from .visualizer import render_multi_mode_charts

        report.charts = render_multi_mode_charts(names=names, strain_mat=strain_max_mat, pair_records=pair_records)

    emit(100, "多机互检完成！")
    return report
