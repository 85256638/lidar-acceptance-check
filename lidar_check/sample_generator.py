"""内置室内走廊仿真点云生成器（用于一键模拟体验与自动化单元测试）。

可一键生成两类逼真的走廊/通道点云：
1. 健康雷达样本（优质工业水准：形变 <0.2 mm/m，平墙 RMS ~9.5 mm，热漂 <0.6 mm，回波 99.9%）。
2. 故障雷达样本（模拟典型出厂光学畸变个体：Y/Z 等比拉伸 +2.4 mm/m + 斜拉歪斜 +2.1 mm/m，
   附带轻微平墙鼓包与热漂移），让用户拆箱真机前就能直观体验“合格 vs 退换”的完整检测效果。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .pcd_io import write_pcd_binary
from .registration import rodrigues_matrix, rot_x


def _build_corridor_world(
    length_m: float = 12.5,
    width_m: float = 4.200,
    height_m: float = 3.200,
    seed: int = 101,
) -> np.ndarray:
    """构建逼真室内走廊世界点云（尽头平墙 + 左右双墙 + 地顶 + 两根立柱，原点在入口中心）。"""
    rng = np.random.default_rng(seed)
    half_w = width_m * 0.5
    half_h = height_m * 0.5

    clouds = []

    # 1. 尽头正面平墙 (x = length_m)
    n_front = 18_000
    y_f = rng.uniform(-half_w, half_w, n_front)
    z_f = rng.uniform(-half_h, half_h, n_front)
    x_f = np.full(n_front, length_m)
    clouds.append(np.column_stack((x_f, y_f, z_f)))

    # 2. 左墙 (y = +half_w) 与右墙 (y = -half_w)，x ∈ [2.0, length_m]
    for side in (-1.0, 1.0):
        n_side = 16_000
        xs = rng.uniform(2.0, length_m, n_side)
        zs = rng.uniform(-half_h, half_h, n_side)
        ys = np.full(n_side, side * half_w)
        clouds.append(np.column_stack((xs, ys, zs)))

    # 3. 地面 (z = -half_h) 与天花板 (z = +half_h)
    for side in (-1.0, 1.0):
        n_hz = 15_000
        xs = rng.uniform(2.0, length_m, n_hz)
        ys = rng.uniform(-half_w, half_w, n_hz)
        zs = np.full(n_hz, side * half_h)
        clouds.append(np.column_stack((xs, ys, zs)))

    # 4. 两侧各加一根不对称凸出立柱（增强纵深与滚转几何约束，贴近真实车库/走廊）
    for px, py, pw, pd in [(6.2, half_w - 0.35, 0.35, 0.50), (10.3, -half_w + 0.30, 0.30, 0.45)]:
        n_p = 2_500
        # 朝向传感器的柱面
        yp = rng.uniform(py - pw * 0.5, py + pw * 0.5, n_p)
        zp = rng.uniform(-half_h, half_h, n_p)
        xp = np.full(n_p, px - pd * 0.5)
        clouds.append(np.column_stack((xp, yp, zp)))

    return np.vstack(clouds)


def simulate_sensor_scan(
    world_pts: np.ndarray,
    sensor_roll_deg: float = 0.0,
    sensor_pose_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    sensor_tilt_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    strain_mm_per_m: Optional[np.ndarray] = None,
    noise_sigma_mm: float = 9.0,
    wall_bow_mm: float = 0.0,
    drop_zero_ratio: float = 0.001,
    seed: int = 202,
) -> np.ndarray:
    """将世界点云变换到雷达传感器坐标系，并注入可控畸变/噪声/弯曲/零点掉包。"""
    rng = np.random.default_rng(seed)

    # 世界 -> 传感器刚性变换（包含人为摆放小偏角与 90° 侧翻）
    R_roll = rot_x(sensor_roll_deg)[:3, :3]
    omega_small = np.deg2rad(np.asarray(sensor_tilt_deg, dtype=np.float64))
    R_small = rodrigues_matrix(omega_small)
    # 传感器坐标 p_s = R_sensor_from_world @ (p_w - t_sensor)
    R_sw = R_roll @ R_small
    t_w = np.asarray(sensor_pose_offset, dtype=np.float64)
    p_s = (world_pts - t_w) @ R_sw.T

    # 注入传感器固有的三维非刚性出厂畸变（在传感器自身坐标系中发生！）
    if strain_mm_per_m is not None:
        E = np.asarray(strain_mm_per_m, dtype=np.float64) / 1000.0
        M = np.eye(3, dtype=np.float64) + E
        p_s = p_s @ M.T

    # 注入径向测距弯曲（如平墙碗形变形）
    if abs(wall_bow_mm) > 1e-3:
        r2_yz = p_s[:, 1] ** 2 + p_s[:, 2] ** 2
        # 在 2 米半径（4 米宽墙边缘）处弯曲 wall_bow_mm
        bow_m = (wall_bow_mm / 1000.0) * (r2_yz / 4.0)
        p_s[:, 0] += bow_m

    # 注入沿射线方向的激光测距随机噪点
    if noise_sigma_mm > 0:
        norms = np.linalg.norm(p_s, axis=1, keepdims=True)
        dirs = p_s / np.maximum(norms, 1e-6)
        radial_noise = rng.normal(0.0, noise_sigma_mm / 1000.0, size=(len(p_s), 1))
        p_s = p_s + dirs * radial_noise

    # 注入一定比例的 (0,0,0) 无效回波
    if drop_zero_ratio > 0:
        n_zero = max(1, int(len(p_s) * drop_zero_ratio))
        zeros = np.zeros((n_zero, 3), dtype=np.float64)
        p_s = np.vstack((p_s, zeros))

    return p_s


def create_demo_single_dataset(
    out_dir: str | Path,
    scenario: str = "healthy",
) -> Dict[str, object]:
    """在指定目录生成一套完整的单机自检模拟数据集，返回路径与钢卷尺参数。

    scenario:
      - "healthy": 模拟优质健康雷达（全项通过，可放主基准位）
      - "defective": 模拟带典型出厂光学畸变的故障雷达（明显超标，建议退换）
    """
    out = Path(out_dir)
    true_width = 4.200
    true_height = 3.200
    slice_x = 9.0
    world = _build_corridor_world(length_m=12.5, width_m=true_width, height_m=true_height, seed=101)

    if scenario == "healthy":
        # 优质机：形变仅 0.15 mm/m，噪点 9.5 mm，热漂 0.6 mm，回波 99.9%
        strain = np.array(
            [
                [0.05, 0.08, -0.05],
                [0.08, 0.15, 0.12],
                [-0.05, 0.12, -0.10],
            ],
            dtype=np.float64,
        )
        noise_mm = 9.5
        bow_mm = 0.8
        thermal_offset = (0.0005, 0.0002, -0.0002)
        thermal_tilt = (0.002, 0.003, -0.002)
        drop_ratio = 0.001
        name = "模拟示例-优质健康雷达(SN-OK01)"
    else:
        # 故障机：模拟典型出厂光学畸变（Eyy=+2.4, Ezz=+2.2, Eyz=+2.1 mm/m）+ 6.5mm 墙弯曲 + 5.2mm 热漂
        strain = np.array(
            [
                [0.10, 0.35, -0.25],
                [0.35, 2.40, 2.10],
                [-0.25, 2.10, 2.20],
            ],
            dtype=np.float64,
        )
        noise_mm = 11.2
        bow_mm = 6.5
        thermal_offset = (0.0052, 0.0008, -0.0006)
        thermal_tilt = (0.005, 0.012, -0.008)
        drop_ratio = 0.002
        name = "模拟示例-问题畸变雷达(SN-BAD65)"

    # 1. 冷态 0°（带轻微热前偏移）
    p_cold = simulate_sensor_scan(
        world,
        sensor_roll_deg=0.0,
        sensor_pose_offset=thermal_offset,
        sensor_tilt_deg=thermal_tilt,
        strain_mm_per_m=strain,
        noise_sigma_mm=noise_mm,
        wall_bow_mm=bow_mm,
        drop_zero_ratio=drop_ratio,
        seed=201,
    )
    # 2. 热态 0° 正放
    p_warm0 = simulate_sensor_scan(
        world,
        sensor_roll_deg=0.0,
        sensor_pose_offset=(0.0, 0.0, 0.0),
        sensor_tilt_deg=(0.0, 0.0, 0.0),
        strain_mm_per_m=strain,
        noise_sigma_mm=noise_mm,
        wall_bow_mm=bow_mm,
        drop_zero_ratio=drop_ratio,
        seed=202,
    )
    # 3. 热态 90° 侧躺（允许真实人工摆放的几厘米平移和 3° 小偏差）
    p_roll90 = simulate_sensor_scan(
        world,
        sensor_roll_deg=91.8,
        sensor_pose_offset=(0.02, -0.04, 0.05),
        sensor_tilt_deg=(0.0, 1.5, -2.1),
        strain_mm_per_m=strain,
        noise_sigma_mm=noise_mm,
        wall_bow_mm=bow_mm,
        drop_zero_ratio=drop_ratio,
        seed=203,
    )

    d_cold = out / "01_cold_0deg"
    d_warm0 = out / "02_warm_0deg"
    d_roll90 = out / "03_warm_90roll"
    write_pcd_binary(d_cold / "frame_001.pcd", p_cold)
    write_pcd_binary(d_warm0 / "frame_001.pcd", p_warm0)
    write_pcd_binary(d_roll90 / "frame_001.pcd", p_roll90)

    return {
        "lidar_name": name,
        "cold_0deg": str(d_cold),
        "warm_0deg": str(d_warm0),
        "warm_90roll": str(d_roll90),
        "slice_x_m": slice_x,
        "true_width_m": true_width,
        "true_height_m": true_height,
    }


def create_demo_multi_dataset(out_dir: str | Path) -> Dict[str, object]:
    """生成 3 台新机并排互检模拟数据集（2 台健康 + 1 台畸变坏机，用于验证自动抓坏机）。"""
    out = Path(out_dir)
    world = _build_corridor_world(length_m=12.5, width_m=4.6, height_m=3.4, seed=301)

    configs = [
        (
            "新机A(健康)",
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            np.array([[0.0, 0.05, 0.0], [0.05, 0.10, 0.08], [0.0, 0.08, -0.06]]),
            311,
        ),
        (
            "新机B(健康)",
            (0.02, 0.65, 0.01),
            (0.5, -0.8, 2.2),
            np.array([[0.0, -0.04, 0.02], [-0.04, -0.12, -0.05], [0.02, -0.05, 0.10]]),
            312,
        ),
        (
            "新机C(带畸变)",
            (-0.03, -0.70, 0.02),
            (-0.6, 1.0, -2.5),
            np.array([[0.10, 0.25, -0.15], [0.25, 2.50, 2.00], [-0.15, 2.00, 2.30]]),
            313,
        ),
    ]

    units = []
    for name, offset, tilt, strain, seed in configs:
        pts = simulate_sensor_scan(
            world,
            sensor_roll_deg=0.0,
            sensor_pose_offset=offset,
            sensor_tilt_deg=tilt,
            strain_mm_per_m=strain,
            noise_sigma_mm=9.5,
            seed=seed,
        )
        folder = out / name
        write_pcd_binary(folder / "frame_001.pcd", pts)
        units.append({"name": name, "path": str(folder)})

    return {"units": units, "reference_index": None}
