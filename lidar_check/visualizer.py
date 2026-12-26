"""无界面高清诊断图生成器（Matplotlib Agg，自动适配中文字体）。"""

from __future__ import annotations

import base64
import io
import math
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from .geometry import CorridorSliceReport, FrontWallReport
from .registration import AlignmentResult


def _configure_cjk_font() -> None:
    """自动检测本机可用中文字体，避免中文变成方框。"""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "Source Han Sans SC",
        "DejaVu Sans",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in candidates if name in available]
    if chosen:
        plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


_configure_cjk_font()


def _fig_to_data_uri(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _sample_pts(pts: np.ndarray, max_n: int = 12_000) -> np.ndarray:
    if len(pts) <= max_n:
        return pts
    step = max(1, len(pts) // max_n)
    return pts[::step]


def render_single_mode_charts(
    pts_warm0: np.ndarray,
    pts_roll_aligned: np.ndarray,
    roll_res: AlignmentResult,
    wall_rep: FrontWallReport,
    slice_rep: CorridorSliceReport,
    thermal_res: Optional[AlignmentResult] = None,
) -> Dict[str, str]:
    """生成单机自检模式下的 3~4 张诊断图（返回 base64 PNG data URI 字典）。"""
    charts: Dict[str, str] = {}

    # 图 1：0° 正放 vs 90° 侧躺对齐叠加图（俯视 X-Y + 正视 Y-Z）
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    p0 = _sample_pts(pts_warm0, 10_000)
    p9 = _sample_pts(pts_roll_aligned, 10_000)

    axes[0].scatter(p0[:, 0], p0[:, 1], s=0.7, c="#2563eb", alpha=0.45, label="0° 正放")
    axes[0].scatter(p9[:, 0], p9[:, 1], s=0.7, c="#ea580c", alpha=0.45, label="90° 侧躺对齐后")
    axes[0].set_title(f"俯视图 (X-Y)：重合率 {roll_res.fitness * 100:.1f}%", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("前视深度 X (m)")
    axes[0].set_ylabel("左右坐标 Y (m)")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(markerscale=6, loc="upper right", fontsize=9)

    axes[1].scatter(p0[:, 1], p0[:, 2], s=0.7, c="#2563eb", alpha=0.45, label="0° 正放")
    axes[1].scatter(p9[:, 1], p9[:, 2], s=0.7, c="#ea580c", alpha=0.45, label="90° 侧躺对齐后")
    axes[1].set_title(
        f"正视图 (Y-Z)：实测侧翻 {roll_res.roll_deg:+.1f}° · 刚性 RMS {roll_res.inlier_rmse_mm:.1f} mm",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("左右坐标 Y (m)")
    axes[1].set_ylabel("上下坐标 Z (m)")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(markerscale=6, loc="upper right", fontsize=9)

    fig.suptitle("图 1：0° 正放 vs 90° 侧躺点云对齐核验（蓝橙重合越紧越健康）", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    charts["roll_overlay"] = _fig_to_data_uri(fig)

    # 图 2：尽头平墙 4 米核心区平整度/弯曲热力图
    if wall_rep.found and wall_rep.patch_u is not None and len(wall_rep.patch_u) > 50:
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        vmax = max(15.0, min(35.0, float(np.percentile(np.abs(wall_rep.patch_err_mm), 98))))
        sc = ax.scatter(
            wall_rep.patch_u,
            wall_rep.patch_v,
            c=wall_rep.patch_err_mm,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            s=2.0,
            alpha=0.8,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("法向偏离拟合平面误差 (mm)")
        ax.set_title(
            f"图 2：{wall_rep.distance_m:.1f} m 正面平墙误差分布（噪点 RMS={wall_rep.rms_mm:.1f} mm，弯曲={wall_rep.bow_mm:.1f} mm）",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("墙面横向 U (m)")
        ax.set_ylabel("墙面竖向 V (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        charts["front_wall"] = _fig_to_data_uri(fig)

    # 图 3：通道指定深度切片截面图（左右墙 & 地顶拟合线）
    if len(slice_rep.slice_points) > 100:
        fig, ax = plt.subplots(figsize=(7.6, 4.5))
        sp = slice_rep.slice_points
        ax.scatter(sp[:, 1], sp[:, 2], s=1.2, c="#475569", alpha=0.45, label="切片原始点云")

        y_min, y_max = float(np.percentile(sp[:, 1], 1)), float(np.percentile(sp[:, 1], 99))
        z_min, z_max = float(np.percentile(sp[:, 2], 1)), float(np.percentile(sp[:, 2], 99))
        x0 = slice_rep.slice_x_m

        if slice_rep.width.found and slice_rep.width.plane_neg and slice_rep.width.plane_pos:
            zs = np.linspace(z_min, z_max, 50)
            for (nrm, d_val), lbl in [
                (slice_rep.width.plane_neg, "拟合右/负侧墙"),
                (slice_rep.width.plane_pos, "拟合左/正侧墙"),
            ]:
                if abs(nrm[1]) > 0.3:
                    ys = (-d_val - nrm[0] * x0 - nrm[2] * zs) / nrm[1]
                    ax.plot(ys, zs, color="#dc2626", linewidth=2.2, linestyle="-", label=lbl)

        if slice_rep.height.found and slice_rep.height.plane_neg and slice_rep.height.plane_pos:
            ys = np.linspace(y_min, y_max, 50)
            for (nrm, d_val), lbl in [
                (slice_rep.height.plane_neg, "拟合地面"),
                (slice_rep.height.plane_pos, "拟合天花板"),
            ]:
                if abs(nrm[2]) > 0.3:
                    zs = (-d_val - nrm[0] * x0 - nrm[1] * ys) / nrm[2]
                    ax.plot(ys, zs, color="#16a34a", linewidth=2.2, linestyle="--", label=lbl)

        w_txt = f"宽={slice_rep.width.measured_m:.4f}m" if slice_rep.width.found else "宽=未检出"
        if slice_rep.width.diff_mm is not None:
            w_txt += f" (差{slice_rep.width.diff_mm:+.1f}mm)"
        h_txt = f"高={slice_rep.height.measured_m:.4f}m" if slice_rep.height.found else "高=未检出"
        if slice_rep.height.diff_mm is not None:
            h_txt += f" (差{slice_rep.height.diff_mm:+.1f}mm)"

        ax.set_title(
            f"图 3：深度 X={x0:.1f}±{slice_rep.slice_half_width_m:.1f} m 截面拟合（{w_txt}；{h_txt}）",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("左右坐标 Y (m)")
        ax.set_ylabel("上下坐标 Z (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
        fig.tight_layout()
        charts["corridor_slice"] = _fig_to_data_uri(fig)

    # 图 4：冷机 vs 热机 30 分钟热漂移柱状图（若提供了冷态点云）
    if thermal_res is not None:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        tx, ty, tz = thermal_res.translation_vec_mm
        labels = ["前视深度 X", "左右方向 Y", "上下方向 Z", "总位移模长"]
        vals = [tx, ty, tz, thermal_res.translation_mm]
        colors = [
            "#ef4444" if abs(v) > 4.0 else ("#f59e0b" if abs(v) > 2.0 else "#10b981")
            for v in vals
        ]
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="#334155", linewidth=0.6)
        ax.axhline(2.0, color="#10b981", linestyle="--", linewidth=1.2, label="优质线 (±2 mm)")
        ax.axhline(-2.0, color="#10b981", linestyle="--", linewidth=1.2)
        ax.axhline(4.0, color="#ef4444", linestyle=":", linewidth=1.3, label="拒收线 (±4 mm)")
        ax.axhline(-4.0, color="#ef4444", linestyle=":", linewidth=1.3)
        for b, v in zip(bars, vals):
            offset = 0.25 if v >= 0 else -0.45
            ax.text(b.get_x() + b.get_width() / 2, v + offset, f"{v:+.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        lim = max(5.5, max(abs(v) for v in vals) + 1.5)
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("漂移量 (mm)")
        ax.set_title(
            f"图 4：冷机 vs 热机 30 分钟漂移（总位移 {thermal_res.translation_mm:.2f} mm，转角 {thermal_res.rotation_deg:.3f}°）",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout()
        charts["thermal_drift"] = _fig_to_data_uri(fig)

    return charts


def render_multi_mode_charts(
    names: List[str],
    strain_mat: np.ndarray,
    pair_records: List[dict],
) -> Dict[str, str]:
    """生成多机互检两两形变热力矩阵图。"""
    n = len(names)
    fig, ax = plt.subplots(figsize=(max(5.5, 1.45 * n + 2.2), max(4.4, 1.15 * n + 1.8)))
    disp = np.where(np.isnan(strain_mat), 0.0, strain_mat)
    im = ax.imshow(disp, cmap="YlOrRd", vmin=0.0, vmax=max(2.5, float(np.nanmax(disp)) * 1.1))
    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("两机最大三维形变差 (mm/m)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax.set_yticklabels(names, fontsize=10)

    for i in range(n):
        for j in range(n):
            if i == j:
                txt = "—"
                color = "#64748b"
            elif math.isnan(strain_mat[i, j]):
                txt = "未重合"
                color = "#475569"
            else:
                v = strain_mat[i, j]
                txt = f"{v:.2f}"
                color = "#ffffff" if v >= 1.4 else "#0f172a"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    ax.set_title("多机两两三维形变矩阵（单位 mm/m：<=0.5 优质，>1.0 拒收）", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    return {"multi_matrix": _fig_to_data_uri(fig)}
