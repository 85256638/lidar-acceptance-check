"""纯 NumPy + SciPy 点云配准与三维非刚性形变张量引擎。

核心功能：
1. 体素降采样与向量化法线估计（自动过滤边缘杂点，仅保留局部平面点）。
2. Coarse-to-Fine Point-to-Plane ICP（Huber 鲁棒加权 + 精确 Rodrigues SO(3) 更新）。
3. 90° 侧躺自检自动初值搜索（自动识别左翻 +90° 或右翻 -90°，并能识破“忘记侧翻”的误操作）。
4. 12 自由度仿射拟合 + 极分解得到对称形变张量 E = (S - I) * 1000（单位 mm/m），
   精准量化激光雷达在长、宽、高三个方向的拉伸与歪斜。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import polar
from scipy.spatial import cKDTree


@dataclass
class AlignmentResult:
    """两帧点云刚性配准与非刚性形变分析结果。"""

    transform: np.ndarray  # (4, 4) src -> ref 刚性变换矩阵
    fitness: float  # 精配准重合率（0~1）
    inlier_rmse_mm: float  # 精配准刚性点到面 RMS 残差 (mm)
    corr_count: int  # 参与形变估计的有效对应点数
    rotation_deg: float  # 相对旋转总角 (deg)
    roll_deg: float  # 绕前视轴 X 的滚转角 (deg)
    translation_mm: float  # 相对平移模长 (mm)
    translation_vec_mm: Tuple[float, float, float]  # (tx, ty, tz) mm
    strain_mm_per_m: Optional[np.ndarray]  # (3, 3) 对称形变张量 (mm/m)
    rms_before_affine_mm: float  # 刚性对齐后点到面 RMS (mm)
    rms_after_affine_mm: float  # 允许形变后点到面 RMS (mm)
    init_label: str = ""  # 胜出的初值标签（如 "+90°" / "-90°"）


def rodrigues_matrix(omega: np.ndarray) -> np.ndarray:
    """旋转向量 -> 精确 3x3 SO(3) 旋转矩阵。"""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = omega / theta
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rot_x(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[1, 1], T[1, 2] = c, -s
    T[2, 1], T[2, 2] = s, c
    return T


def rot_z(deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    return T


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return pts.copy()
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(tr)))


def roll_about_x_deg(R: np.ndarray) -> float:
    """提取绕前视轴 X 的滚转角（范围 -180° ~ +180°）。"""
    return float(np.rad2deg(np.arctan2(R[2, 1], R[1, 1])))


def detect_canonical_rotation(points: np.ndarray) -> Tuple[np.ndarray, str]:
    """自动识别激光雷达前视主轴，将点云对齐到规范坐标系（+X 朝前，+Z 朝上，+Y 朝左）。

    Livox 等常见雷达天然就是 +X 朝前、+Z 朝上，此时直接返回单位阵。
    若其他品牌雷达为 +Y 朝前或 -X 朝前，则自动做 90°/180° 轴重排。
    """
    if len(points) < 100:
        return np.eye(3, dtype=np.float64), "+X (默认)"
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    dirs = points / np.maximum(norms, 1e-6)
    mean_dir = dirs.mean(axis=0)
    dominant = int(np.argmax(np.abs(mean_dir)))
    sign = 1.0 if mean_dir[dominant] >= 0 else -1.0

    # Livox 标准情况：+X 朝前
    if dominant == 0 and sign > 0:
        return np.eye(3, dtype=np.float64), "+X 朝前（标准坐标系）"
    if dominant == 0 and sign < 0:
        R = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
        return R, "-X 朝前（已自动旋正至 +X）"
    if dominant == 1 and sign > 0:
        # +Y 朝前, +Z 朝上 -> 新 +X = 原 +Y, 新 +Y = 原 -X, 新 +Z = 原 +Z
        R = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        return R, "+Y 朝前（已自动旋正至 +X）"
    if dominant == 1 and sign < 0:
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        return R, "-Y 朝前（已自动旋正至 +X）"
    if dominant == 2 and sign > 0:
        # +Z 朝前 -> 新 +X = 原 +Z, 新 +Y = 原 +Y, 新 +Z = 原 -X
        R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        return R, "+Z 朝前（已自动旋正至 +X）"
    R = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    return R, "-Z 朝前（已自动旋正至 +X）"


def voxel_downsample(points: np.ndarray, voxel_size: float, max_points: int = 80_000) -> np.ndarray:
    """纯 NumPy 体素重心降采样。"""
    if len(points) == 0:
        return points.copy()
    keys = np.floor(points / float(voxel_size)).astype(np.int64)
    # 偏移为非负整数后哈希分组，避免高开销 structured array
    mins = keys.min(axis=0)
    shifted = keys - mins
    dims = shifted.max(axis=0) + 1
    flat = shifted[:, 0] + dims[0] * (shifted[:, 1] + dims[1] * shifted[:, 2])
    order = np.argsort(flat, kind="mergesort")
    sorted_flat = flat[order]
    sorted_pts = points[order]
    diff = np.empty(len(sorted_flat), dtype=bool)
    diff[0] = True
    diff[1:] = sorted_flat[1:] != sorted_flat[:-1]
    starts = np.flatnonzero(diff)
    counts = np.diff(np.append(starts, len(sorted_flat)))
    sums = np.add.reduceat(sorted_pts, starts, axis=0)
    down = sums / counts[:, None]
    if len(down) > max_points:
        step = max(1, len(down) // max_points)
        down = down[::step]
    return down


def estimate_normals(
    points: np.ndarray,
    k: int = 20,
    max_radius: float = 0.35,
    max_planarity_ratio: float = 0.09,
) -> Tuple[np.ndarray, np.ndarray]:
    """向量化估计点云法线，并输出每个点是否为干净局部平面的布尔掩码。"""
    n = len(points)
    if n < k + 2:
        return np.zeros_like(points), np.zeros((n,), dtype=bool)

    tree = cKDTree(points)
    k_eff = min(k, n)
    dists, idxs = tree.query(points, k=k_eff, workers=-1)

    # 分批做协方差矩阵特征分解，控制峰值内存
    normals = np.zeros((n, 3), dtype=np.float64)
    planar_mask = np.zeros((n,), dtype=bool)
    batch = 15_000

    for s in range(0, n, batch):
        e = min(n, s + batch)
        b_dists = dists[s:e]
        b_idxs = idxs[s:e]
        nbrs = points[b_idxs]  # (B, K, 3)
        # 剔除超出半径的邻居（用中心点替代以防拉歪法线）
        within = b_dists <= max_radius
        valid_cnt = within.sum(axis=1)
        ok_cnt = valid_cnt >= 8

        # 掩码加权均值
        w = within.astype(np.float64)[:, :, None]
        w_sum = np.maximum(valid_cnt[:, None].astype(np.float64), 1.0)
        mean = (nbrs * w).sum(axis=1) / w_sum  # (B, 3)
        centered = (nbrs - mean[:, None, :]) * w
        cov = np.einsum("bki,bkj->bij", centered, centered) / w_sum[:, :, None]
        evals, evecs = np.linalg.eigh(cov)  # 特征值从小到大
        nrm = evecs[:, :, 0]  # 最小特征值对应法线

        # 统一朝向传感器原点（0,0,0）
        to_origin = -points[s:e]
        flip = np.einsum("ij,ij->i", nrm, to_origin) < 0
        nrm[flip] = -nrm[flip]

        ev_sum = np.maximum(evals.sum(axis=1), 1e-12)
        curvature = evals[:, 0] / ev_sum
        # 排除退化线段（第二特征值也极小）
        linearity = (evals[:, 2] - evals[:, 1]) / np.maximum(evals[:, 2], 1e-12)
        is_plane = ok_cnt & (curvature < max_planarity_ratio) & (linearity < 0.92)

        normals[s:e] = nrm
        planar_mask[s:e] = is_plane

    return normals, planar_mask


def icp_point_to_plane(
    src_pts: np.ndarray,
    ref_pts: np.ndarray,
    ref_normals: np.ndarray,
    ref_tree: cKDTree,
    init_T: np.ndarray,
    max_dist: float,
    max_iters: int = 30,
    huber_delta: float = 0.03,
) -> Tuple[np.ndarray, float, float, int]:
    """鲁棒 Point-to-Plane ICP（Huber IRLS + 精确 SO(3) 指数更新）。"""
    T = np.array(init_T, dtype=np.float64, copy=True)
    fitness = 0.0
    rmse = float("inf")
    inliers = 0

    for _ in range(max_iters):
        sp = transform_points(src_pts, T)
        dists, idxs = ref_tree.query(sp, distance_upper_bound=max_dist, workers=-1)
        ok = np.isfinite(dists)
        inliers = int(ok.sum())
        if inliers < 50:
            break

        P = sp[ok]
        Q = ref_pts[idxs[ok]]
        N = ref_normals[idxs[ok]]
        r = np.einsum("ij,ij->i", Q - P, N)

        # Huber 鲁棒权重，抑制门框/杂物/行人等偶发离群点
        abs_r = np.abs(r)
        w = np.where(abs_r <= huber_delta, 1.0, huber_delta / np.maximum(abs_r, 1e-9))

        pxn = np.cross(P, N)
        J = np.hstack((pxn, N))  # (M, 6)
        Jw = J * w[:, None]
        H = Jw.T @ J + 1e-6 * np.eye(6)
        g = Jw.T @ r
        try:
            xi = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        omega = xi[:3]
        trans = xi[3:]
        step = np.eye(4, dtype=np.float64)
        step[:3, :3] = rodrigues_matrix(omega)
        step[:3, 3] = trans
        T = step @ T

        fitness = float(inliers) / float(max(len(src_pts), 1))
        rmse = float(np.sqrt(np.mean(r * r)))

        if np.linalg.norm(omega) < 1e-5 and np.linalg.norm(trans) < 1e-5:
            break

    return T, fitness, rmse, inliers


def estimate_strain_tensor(
    src_aligned: np.ndarray,
    ref_pts: np.ndarray,
    ref_normals: np.ndarray,
    ref_tree: cKDTree,
    max_dist: float = 0.06,
    huber_delta: float = 0.025,
) -> Tuple[Optional[np.ndarray], int, float, float]:
    """基于已刚性对齐的点云，估计 12 自由度仿射残差并极分解出 3x3 对称形变张量 (mm/m)。"""
    dists, idxs = ref_tree.query(src_aligned, distance_upper_bound=max_dist, workers=-1)
    ok = np.isfinite(dists)
    n_ok = int(ok.sum())
    if n_ok < 800:
        return None, n_ok, float("nan"), float("nan")

    P = src_aligned[ok]
    Q = ref_pts[idxs[ok]]
    N = ref_normals[idxs[ok]]

    # 仅剔除极端几何误差点（> 5.5 cm 法向差）
    rhs_raw = np.einsum("ij,ij->i", Q - P, N)
    keep = np.abs(rhs_raw) < 0.055
    if int(keep.sum()) < 800:
        keep = np.ones(len(rhs_raw), dtype=bool)
    P, Q, N = P[keep], Q[keep], N[keep]

    mu = P.mean(axis=0)
    Pc = P - mu
    Qc = Q - mu
    rhs = np.einsum("ij,ij->i", Qc - Pc, N)

    A = np.column_stack(
        [
            Pc[:, 0] * N[:, 0],
            Pc[:, 1] * N[:, 0],
            Pc[:, 2] * N[:, 0],
            Pc[:, 0] * N[:, 1],
            Pc[:, 1] * N[:, 1],
            Pc[:, 2] * N[:, 1],
            Pc[:, 0] * N[:, 2],
            Pc[:, 1] * N[:, 2],
            Pc[:, 2] * N[:, 2],
            N[:, 0],
            N[:, 1],
            N[:, 2],
        ]
    )

    # 3 轮 Huber IRLS，防止单处动态遮挡物拉偏整机形变张量
    w = np.ones(len(rhs), dtype=np.float64)
    x = np.zeros(12, dtype=np.float64)
    for _ in range(3):
        Aw = A * w[:, None]
        H = Aw.T @ A + 1e-6 * np.eye(12)
        g = Aw.T @ rhs
        x, _, _, _ = np.linalg.lstsq(H, g, rcond=None)
        res = rhs - A @ x
        abs_res = np.abs(res)
        w = np.where(abs_res <= huber_delta, 1.0, huber_delta / np.maximum(abs_res, 1e-9))

    M = np.eye(3, dtype=np.float64) + x[:9].reshape(3, 3)
    _, S = polar(M)
    E = (S - np.eye(3, dtype=np.float64)) * 1000.0
    E = 0.5 * (E + E.T)

    rms_before = float(np.sqrt(np.mean(rhs * rhs)) * 1000.0)
    res_after = rhs - A @ x
    rms_after = float(np.sqrt(np.mean(res_after * res_after)) * 1000.0)
    return E, int(len(rhs)), rms_before, rms_after


def prepare_reference_cloud(
    pts: np.ndarray,
    voxel_coarse: float = 0.06,
    voxel_fine: float = 0.035,
) -> dict:
    """预处理参考点云（粗/精体素 + 法线 + KDTree），供多次配准复用。"""
    p_c = voxel_downsample(pts, voxel_coarse, max_points=35_000)
    n_c, m_c = estimate_normals(p_c, k=18, max_radius=0.40)
    if m_c.sum() >= 300:
        p_c, n_c = p_c[m_c], n_c[m_c]
    t_c = cKDTree(p_c)

    p_f = voxel_downsample(pts, voxel_fine, max_points=65_000)
    n_f, m_f = estimate_normals(p_f, k=20, max_radius=0.30)
    if m_f.sum() >= 500:
        p_f, n_f = p_f[m_f], n_f[m_f]
    t_f = cKDTree(p_f)

    return {
        "coarse_pts": p_c,
        "coarse_normals": n_c,
        "coarse_tree": t_c,
        "fine_pts": p_f,
        "fine_normals": n_f,
        "fine_tree": t_f,
    }


def align_and_measure_strain(
    src_pts: np.ndarray,
    ref_pack: dict,
    init_candidates: Sequence[Tuple[str, np.ndarray]],
    compute_strain: bool = True,
) -> AlignmentResult:
    """尝试多个初值（如 +90°/-90° 侧躺或多偏航角），选出最优配准并测算三维形变。"""
    src_c = voxel_downsample(src_pts, 0.06, max_points=30_000)
    src_f = voxel_downsample(src_pts, 0.035, max_points=55_000)

    best_score = -1.0
    best_T = np.eye(4, dtype=np.float64)
    best_label = ""

    for label, T0 in init_candidates:
        T1, fit1, rmse1, _ = icp_point_to_plane(
            src_c,
            ref_pack["coarse_pts"],
            ref_pack["coarse_normals"],
            ref_pack["coarse_tree"],
            T0,
            max_dist=0.75,
            max_iters=22,
            huber_delta=0.10,
        )
        T2, fit2, rmse2, _ = icp_point_to_plane(
            src_c,
            ref_pack["coarse_pts"],
            ref_pack["coarse_normals"],
            ref_pack["coarse_tree"],
            T1,
            max_dist=0.25,
            max_iters=20,
            huber_delta=0.05,
        )
        # 综合重合率与残差打分
        score = fit2 - 1.5 * min(rmse2, 0.25)
        if score > best_score:
            best_score = score
            best_T = T2
            best_label = label

    # 精配准
    T_fine, fit_f, rmse_f, inliers_f = icp_point_to_plane(
        src_f,
        ref_pack["fine_pts"],
        ref_pack["fine_normals"],
        ref_pack["fine_tree"],
        best_T,
        max_dist=0.08,
        max_iters=30,
        huber_delta=0.025,
    )

    R = T_fine[:3, :3]
    t_mm = T_fine[:3, 3] * 1000.0
    rot_deg = rotation_angle_deg(R)
    r_x_deg = roll_about_x_deg(R)

    strain = None
    corr_n = inliers_f
    rms_b = rmse_f * 1000.0
    rms_a = rms_b

    if compute_strain:
        src_aligned = transform_points(src_f, T_fine)
        strain, corr_n, rms_b, rms_a = estimate_strain_tensor(
            src_aligned,
            ref_pack["fine_pts"],
            ref_pack["fine_normals"],
            ref_pack["fine_tree"],
            max_dist=0.06,
        )

    return AlignmentResult(
        transform=T_fine,
        fitness=fit_f,
        inlier_rmse_mm=rmse_f * 1000.0,
        corr_count=corr_n,
        rotation_deg=rot_deg,
        roll_deg=r_x_deg,
        translation_mm=float(np.linalg.norm(t_mm)),
        translation_vec_mm=(float(t_mm[0]), float(t_mm[1]), float(t_mm[2])),
        strain_mm_per_m=strain,
        rms_before_affine_mm=rms_b,
        rms_after_affine_mm=rms_a,
        init_label=best_label,
    )
