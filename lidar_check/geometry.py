"""室内场景几何体检模块。

包含两项核心几何体检（不依赖标尺雷达）：
1. 尽头平墙体检（噪点厚度 RMS + 4 米宽度内平面弯曲度 Bow）：
   自动从 +X 朝前视角找到远处正面平墙（默认 6~22 m 范围内点数最多的朝前垂直墙面），
   拟合平面并计算法向噪点厚度、分格中位弯曲差（排除零星开关/挂钩干扰）。
2. 指定深度切片的通道净宽 / 净高实测（对比钢卷尺真值，专抓等比例整体放大/缩小）：
   在 x ∈ [slice_x - 0.6, slice_x + 0.6] m 切片内，自动拟合左右两面竖墙（求通道净宽）
   和地面/天花板两面水平面（求净高），几千点拟合平面将单点噪声压到 <0.3 mm。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class FrontWallReport:
    """尽头平墙噪点与弯曲度分析结果。"""

    found: bool
    distance_m: float = 0.0
    width_m: float = 0.0
    height_m: float = 0.0
    point_count: int = 0
    rms_mm: float = 0.0
    robust_sigma_mm: float = 0.0
    bow_mm: float = 0.0
    # 以下供绘图使用
    patch_u: Optional[np.ndarray] = None  # 墙面横向坐标 (m)
    patch_v: Optional[np.ndarray] = None  # 墙面竖向坐标 (m)
    patch_err_mm: Optional[np.ndarray] = None  # 法向残差 (mm)
    message: str = ""


@dataclass
class PlanePairResult:
    """一对平行平面（左/右墙 或 地面/天花板）的拟合间距结果。"""

    found: bool
    measured_m: float = 0.0
    true_m: Optional[float] = None
    diff_mm: Optional[float] = None
    scale_mm_per_m: Optional[float] = None
    count_neg: int = 0
    count_pos: int = 0
    angle_between_deg: float = 0.0
    # 供截面可视化绘图使用
    plane_neg: Optional[Tuple[np.ndarray, float]] = None  # (normal, d) s.t. n·p + d = 0
    plane_pos: Optional[Tuple[np.ndarray, float]] = None
    message: str = ""


@dataclass
class CorridorSliceReport:
    """通道切片净宽 / 净高分析结果。"""

    slice_x_m: float
    slice_half_width_m: float
    slice_points: np.ndarray  # (M, 3) 切片内点云（供绘图）
    width: PlanePairResult
    height: PlanePairResult


def fit_plane_ransac(
    points: np.ndarray,
    expected_axis: np.ndarray,
    axis_cos_min: float = 0.85,
    inlier_thresh_m: float = 0.04,
    n_iters: int = 240,
    seed: int = 42,
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """定向约束 RANSAC 平面拟合（确保法线大致指向 expected_axis）。

    返回 (normal, d, inlier_mask)，满足 normal · p + d = 0 且 normal · expected_axis >= 0。
    """
    n = len(points)
    if n < 60:
        return None
    exp_axis = np.asarray(expected_axis, dtype=np.float64)
    exp_axis = exp_axis / np.linalg.norm(exp_axis)

    rng = np.random.default_rng(seed)
    # 若点太多，先随机抽样 8000 点做 RANSAC 提速，最后对全量点精拟合
    if n > 8000:
        sub_idx = rng.choice(n, size=8000, replace=False)
        sub = points[sub_idx]
    else:
        sub = points

    best_cnt = 0
    best_n = None
    best_d = 0.0
    m = len(sub)

    for _ in range(n_iters):
        idx = rng.choice(m, size=3, replace=False)
        p0, p1, p2 = sub[idx[0]], sub[idx[1]], sub[idx[2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(nrm))
        if norm_len < 1e-5:
            continue
        nrm /= norm_len
        dot = float(np.dot(nrm, exp_axis))
        if abs(dot) < axis_cos_min:
            continue
        if dot < 0:
            nrm = -nrm
        d = -float(np.dot(nrm, p0))
        cnt = int(np.sum(np.abs(sub @ nrm + d) < inlier_thresh_m))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = nrm
            best_d = d

    if best_n is None or best_cnt < 40:
        return None

    # 全量内点 SVD 精化
    mask = np.abs(points @ best_n + best_d) < inlier_thresh_m
    if int(mask.sum()) < 50:
        return None
    inliers = points[mask]
    mu = inliers.mean(axis=0)
    _, _, vh = np.linalg.svd(inliers - mu, full_matrices=False)
    nrm = vh[-1]
    if float(np.dot(nrm, exp_axis)) < 0:
        nrm = -nrm
    d = -float(np.dot(nrm, mu))
    # 再次收敛内点
    mask = np.abs(points @ nrm + d) < inlier_thresh_m
    if int(mask.sum()) < 50:
        return None
    inliers = points[mask]
    mu = inliers.mean(axis=0)
    _, _, vh = np.linalg.svd(inliers - mu, full_matrices=False)
    nrm = vh[-1]
    if float(np.dot(nrm, exp_axis)) < 0:
        nrm = -nrm
    d = -float(np.dot(nrm, mu))
    mask = np.abs(points @ nrm + d) < inlier_thresh_m
    return nrm, d, mask


def analyze_front_wall(
    points: np.ndarray,
    min_depth_m: float = 5.0,
    max_depth_m: float = 25.0,
    max_patch_span_m: float = 4.2,
) -> FrontWallReport:
    """自动识别 5~25 m 处正面平墙，测算噪点厚度 RMS 与 4 米范围内平面弯曲度。"""
    if len(points) < 300:
        return FrontWallReport(found=False, message="点云点数过少，无法检测正面平墙")

    in_depth = points[(points[:, 0] >= min_depth_m) & (points[:, 0] <= max_depth_m)]
    if len(in_depth) < 300:
        return FrontWallReport(found=False, message=f"{min_depth_m:.0f}~{max_depth_m:.0f} m 范围内点云不足")

    # 用 X 方向直方图找最明显的远端正面墙深度带（偏好较远且点数丰富的墙）
    bins = np.arange(min_depth_m, max_depth_m + 0.25, 0.25)
    hist, edges = np.histogram(in_depth[:, 0], bins=bins)
    if hist.max() < 150:
        return FrontWallReport(found=False, message="未检测到明显的正面平墙")

    # 从前 5 个高密度峰值中逐一尝试 RANSAC，取有效面积与点数最佳的正面大墙
    top_bins = np.argsort(hist)[::-1][:6]
    best_fit = None
    best_score = -1.0

    for b in top_bins:
        if hist[b] < 120:
            continue
        x_lo = edges[b] - 0.35
        x_hi = edges[b + 1] + 0.35
        band = in_depth[(in_depth[:, 0] >= x_lo) & (in_depth[:, 0] <= x_hi)]
        fit = fit_plane_ransac(band, expected_axis=np.array([1.0, 0.0, 0.0]), axis_cos_min=0.88, inlier_thresh_m=0.05)
        if fit is None:
            continue
        nrm, d, mask = fit
        wall_pts = band[mask]
        span_y = float(np.percentile(wall_pts[:, 1], 97) - np.percentile(wall_pts[:, 1], 3))
        span_z = float(np.percentile(wall_pts[:, 2], 97) - np.percentile(wall_pts[:, 2], 3))
        area = span_y * span_z
        if span_y < 1.2 or span_z < 0.8:
            continue
        # 优先较大面积且距离接近 10~15 m 的平墙
        score = len(wall_pts) * min(area, 16.0)
        if score > best_score:
            best_score = score
            best_fit = (nrm, d, wall_pts)

    if best_fit is None:
        return FrontWallReport(found=False, message="未能在 5~25 m 内找到足够宽的正面平墙（宽度需 >=1.2 m）")

    nrm, d, wall_pts = best_fit
    # 在整个墙面附近收集全部内点（允许最大弯曲 6 cm）
    all_dist = points @ nrm + d
    wall_mask = (np.abs(all_dist) < 0.06) & (points[:, 0] >= min_depth_m) & (points[:, 0] <= max_depth_m)
    wall_pts = points[wall_mask]

    # 裁剪中心 4.2m × 3.2m 核心区域（贴近 4m 级工业目标跨度）
    ym = float(np.median(wall_pts[:, 1]))
    zm = float(np.median(wall_pts[:, 2]))
    half = max_patch_span_m * 0.5
    core_mask = (np.abs(wall_pts[:, 1] - ym) <= half) & (np.abs(wall_pts[:, 2] - zm) <= 1.8)
    if int(core_mask.sum()) >= 300:
        wall_pts = wall_pts[core_mask]

    # 对核心墙面重新 SVD 精拟平面
    mu = wall_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(wall_pts - mu, full_matrices=False)
    nrm = vh[-1]
    if nrm[0] < 0:
        nrm = -nrm
    d = -float(np.dot(nrm, mu))
    err_mm = (wall_pts @ nrm + d) * 1000.0

    # 剔除 3.5*MAD 极端飞点后再算 RMS，避免墙上单个挂钩/插座干扰
    med = float(np.median(err_mm))
    mad = float(np.median(np.abs(err_mm - med)))
    sigma_rob = max(1.4826 * mad, 1.0)
    clean = np.abs(err_mm - med) < max(3.5 * sigma_rob, 25.0)
    if int(clean.sum()) >= 200:
        wall_pts = wall_pts[clean]
        err_mm = err_mm[clean]

    rms_mm = float(np.sqrt(np.mean(err_mm * err_mm)))
    robust_sigma = float(1.4826 * np.median(np.abs(err_mm - np.median(err_mm))))

    # 将墙面投影到局部 (u, v) 坐标并划分网格算弯曲度（防噪点混入弯曲度）
    u_vec = np.cross(np.array([0.0, 0.0, 1.0]), nrm)
    if np.linalg.norm(u_vec) < 1e-3:
        u_vec = np.array([0.0, 1.0, 0.0])
    u_vec = u_vec / np.linalg.norm(u_vec)
    v_vec = np.cross(nrm, u_vec)
    rel = wall_pts - mu
    u = rel @ u_vec
    v = rel @ v_vec

    width_m = float(np.percentile(u, 98) - np.percentile(u, 2))
    height_m = float(np.percentile(v, 98) - np.percentile(v, 2))
    dist_m = float(np.median(wall_pts[:, 0]))

    # 用 2D 二次曲面 Huber 鲁棒拟合提取平墙低频弯曲度（碗形/拱形/马鞍形），
    # 避免把高频单点测距噪点误算进弯曲度
    A_q = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    w_q = np.ones(len(u), dtype=np.float64)
    coef = np.zeros(6, dtype=np.float64)
    for _ in range(3):
        Aw = A_q * w_q[:, None]
        coef, _, _, _ = np.linalg.lstsq(Aw.T @ A_q + 1e-6 * np.eye(6), Aw.T @ err_mm, rcond=None)
        res_q = err_mm - A_q @ coef
        abs_q = np.abs(res_q)
        w_q = np.where(abs_q <= 20.0, 1.0, 20.0 / np.maximum(abs_q, 1e-9))

    surf_mm = A_q @ coef
    if len(surf_mm) >= 100:
        bow_mm = float(np.percentile(surf_mm, 98) - np.percentile(surf_mm, 2))
    else:
        bow_mm = 0.0

    # 绘图点采样上限 25000 点
    if len(u) > 25_000:
        step = len(u) // 25_000
        u_plot, v_plot, e_plot = u[::step], v[::step], err_mm[::step]
    else:
        u_plot, v_plot, e_plot = u, v, err_mm

    return FrontWallReport(
        found=True,
        distance_m=dist_m,
        width_m=width_m,
        height_m=height_m,
        point_count=int(len(wall_pts)),
        rms_mm=rms_mm,
        robust_sigma_mm=robust_sigma,
        bow_mm=bow_mm,
        patch_u=u_plot,
        patch_v=v_plot,
        patch_err_mm=e_plot,
        message=f"已自动识别 {dist_m:.2f} m 处正面平墙（有效区域 {width_m:.2f}×{height_m:.2f} m）",
    )


def _fit_opposing_planes(
    slice_pts: np.ndarray,
    axis_idx: int,
    slice_x_m: float,
    true_dist_m: Optional[float],
    label: str,
) -> PlanePairResult:
    """在深度切片内分别拟合正负两侧平行平面（axis_idx=1 左右墙；axis_idx=2 地顶）。"""
    if len(slice_pts) < 200:
        return PlanePairResult(found=False, true_m=true_dist_m, message=f"{label}切片点数不足")

    coord = slice_pts[:, axis_idx]
    mid = float(np.median(coord))
    # 排除走廊正中间区域，专取两侧外部边界区域
    span = float(np.percentile(coord, 98) - np.percentile(coord, 2))
    if span < 1.0:
        return PlanePairResult(found=False, true_m=true_dist_m, message=f"{label}跨度不足 1 米，未看到双侧平面")

    # 取靠外侧 40% 区域避免中间杂物（桌子、柱子等）干扰
    lo_cut = float(np.percentile(coord, 2)) + 0.35 * span
    hi_cut = float(np.percentile(coord, 98)) - 0.35 * span
    neg_pool = slice_pts[coord <= lo_cut]
    pos_pool = slice_pts[coord >= hi_cut]

    exp_axis = np.zeros(3, dtype=np.float64)
    exp_axis[axis_idx] = 1.0

    fit_neg = fit_plane_ransac(neg_pool, expected_axis=exp_axis, axis_cos_min=0.90, inlier_thresh_m=0.04)
    fit_pos = fit_plane_ransac(pos_pool, expected_axis=exp_axis, axis_cos_min=0.90, inlier_thresh_m=0.04)

    if fit_neg is None or fit_pos is None:
        return PlanePairResult(
            found=False,
            true_m=true_dist_m,
            message=f"在 x={slice_x_m:.1f} m 切片处未能同时拟合出清晰的两侧{label}平面",
        )

    n_neg, d_neg, m_neg = fit_neg
    n_pos, d_pos, m_pos = fit_pos

    # 检查两面墙/地顶夹角（应接近平行）
    cos_ang = float(np.clip(np.dot(n_neg, n_pos), -1.0, 1.0))
    angle_deg = float(np.rad2deg(np.arccos(cos_ang)))

    # 用两侧平均法线在 x = slice_x_m 处精确求间距（消除墙面轻微不平行带来的位置偏差）
    n_avg = n_neg + n_pos
    n_avg /= np.linalg.norm(n_avg)

    # 在切片中心线上分别找两个平面交点
    other_idx = 2 if axis_idx == 1 else 1
    other_mid = float(np.median(slice_pts[:, other_idx]))

    def eval_axis_coord(nrm: np.ndarray, d_val: float) -> float:
        rhs = -d_val - nrm[0] * slice_x_m - nrm[other_idx] * other_mid
        return float(rhs / nrm[axis_idx])

    c_neg = eval_axis_coord(n_neg, d_neg)
    c_pos = eval_axis_coord(n_pos, d_pos)
    p_neg = np.array([slice_x_m, 0.0, 0.0], dtype=np.float64)
    p_pos = np.array([slice_x_m, 0.0, 0.0], dtype=np.float64)
    p_neg[axis_idx], p_neg[other_idx] = c_neg, other_mid
    p_pos[axis_idx], p_pos[other_idx] = c_pos, other_mid

    measured_m = float(abs(np.dot(p_pos - p_neg, n_avg)))

    diff_mm = None
    scale = None
    if true_dist_m is not None and true_dist_m > 0.5:
        diff_mm = float((measured_m - true_dist_m) * 1000.0)
        scale = float(diff_mm / true_dist_m)

    return PlanePairResult(
        found=True,
        measured_m=measured_m,
        true_m=true_dist_m,
        diff_mm=diff_mm,
        scale_mm_per_m=scale,
        count_neg=int(m_neg.sum()),
        count_pos=int(m_pos.sum()),
        angle_between_deg=angle_deg,
        plane_neg=(n_neg, d_neg),
        plane_pos=(n_pos, d_pos),
        message=f"拟合成功（左侧/下侧 {int(m_neg.sum())} 点，右侧/上侧 {int(m_pos.sum())} 点，两面夹角 {angle_deg:.2f}°）",
    )


def analyze_corridor_slice(
    points: np.ndarray,
    slice_x_m: float = 9.0,
    slice_half_width_m: float = 0.65,
    true_width_m: Optional[float] = None,
    true_height_m: Optional[float] = None,
) -> CorridorSliceReport:
    """提取指定深度切片，拟合通道左右墙间距与地顶间距并与钢卷尺对比。"""
    mask = (points[:, 0] >= slice_x_m - slice_half_width_m) & (points[:, 0] <= slice_x_m + slice_half_width_m)
    slice_pts = points[mask]
    width_res = _fit_opposing_planes(slice_pts, axis_idx=1, slice_x_m=slice_x_m, true_dist_m=true_width_m, label="左右墙")
    height_res = _fit_opposing_planes(slice_pts, axis_idx=2, slice_x_m=slice_x_m, true_dist_m=true_height_m, label="地顶")

    if len(slice_pts) > 20_000:
        step = len(slice_pts) // 20_000
        plot_pts = slice_pts[::step]
    else:
        plot_pts = slice_pts

    return CorridorSliceReport(
        slice_x_m=slice_x_m,
        slice_half_width_m=slice_half_width_m,
        slice_points=plot_pts,
        width=width_res,
        height=height_res,
    )
