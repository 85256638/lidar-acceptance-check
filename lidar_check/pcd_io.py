"""纯 NumPy 工业级点云读取器。

支持格式：
- PCD (ascii / binary / binary_compressed，兼容 Livox Viewer、PCL、Open3D 导出的各类点云)
- PLY (ascii / binary_little_endian)
- XYZ / TXT / CSV (空格、制表符或逗号分隔)

设计目标：
- 仅依赖 NumPy，不强依赖 400MB+ 的 Open3D，确保在 Python 3.9–3.14 任意环境中一键安装秒跑。
- 支持直接传入单个文件或包含多帧 .pcd 的文件夹，自动均匀抽帧合并并统计有效回波率。
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np


SUPPORTED_EXTENSIONS = (".pcd", ".ply", ".xyz", ".txt", ".csv")


@dataclass
class LoadedCloud:
    """加载并过滤后的点云及回波统计信息。"""

    points: np.ndarray  # (N, 3) float64，有效三维点（米）
    raw_count: int  # 原始总点数（含无效零点/NaN）
    valid_count: int  # 有效回波点数
    file_count: int  # 参与合并的文件数
    source_paths: List[str]  # 实际读取的文件路径

    @property
    def valid_ratio(self) -> float:
        if self.raw_count <= 0:
            return 0.0
        return float(self.valid_count) / float(self.raw_count)


def lzf_decompress(compressed: bytes, expected_size: int) -> bytes:
    """纯 Python 实现标准 LZF 解压（兼容 PCL binary_compressed PCD）。"""
    in_len = len(compressed)
    out = bytearray(expected_size)
    iidx = 0
    oidx = 0

    while iidx < in_len:
        ctrl = compressed[iidx]
        iidx += 1
        if ctrl < 32:
            # 字面量拷贝 (ctrl + 1 bytes)
            length = ctrl + 1
            if oidx + length > expected_size:
                raise ValueError("LZF 解压溢出：实际字节数超出声明长度")
            out[oidx : oidx + length] = compressed[iidx : iidx + length]
            iidx += length
            oidx += length
        else:
            # 历史回溯拷贝
            length = ctrl >> 5
            ref = oidx - ((ctrl & 0x1F) << 8) - 1
            if length == 7:
                length += compressed[iidx]
                iidx += 1
            ref -= compressed[iidx]
            iidx += 1
            length += 2
            if ref < 0 or oidx + length > expected_size:
                raise ValueError("LZF 解压指针越界，文件可能已损坏")
            if ref + length <= oidx:
                out[oidx : oidx + length] = out[ref : ref + length]
                oidx += length
            else:
                # 重叠区域逐字节展开
                for _ in range(length):
                    out[oidx] = out[ref]
                    oidx += 1
                    ref += 1

    if oidx != expected_size:
        return bytes(out[:oidx])
    return bytes(out)


def _pcd_dtype(type_char: str, size: int) -> np.dtype:
    mapping = {
        ("F", 4): np.dtype("<f4"),
        ("F", 8): np.dtype("<f8"),
        ("I", 1): np.dtype("<i1"),
        ("I", 2): np.dtype("<i2"),
        ("I", 4): np.dtype("<i4"),
        ("I", 8): np.dtype("<i8"),
        ("U", 1): np.dtype("<u1"),
        ("U", 2): np.dtype("<u2"),
        ("U", 4): np.dtype("<u4"),
        ("U", 8): np.dtype("<u8"),
    }
    key = (type_char.upper(), int(size))
    if key not in mapping:
        raise ValueError(f"不支持的 PCD 字段类型: TYPE={type_char}, SIZE={size}")
    return mapping[key]


def read_pcd_xyz(path: Path) -> np.ndarray:
    """读取单个 PCD 文件（支持 ascii / binary / binary_compressed），返回 (N, 3) float64。"""
    raw = path.read_bytes()
    header_lines: List[str] = []
    pos = 0
    data_mode = ""
    raw_len = len(raw)

    while pos < raw_len:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            line_bytes = raw[pos:]
            pos = raw_len
        else:
            line_bytes = raw[pos:nl]
            pos = nl + 1
        line = line_bytes.decode("ascii", errors="ignore").strip()
        if not line or line.startswith("#"):
            continue
        header_lines.append(line)
        if line.upper().startswith("DATA "):
            data_mode = line.split(None, 1)[1].strip().lower()
            break

    if not data_mode:
        raise ValueError(f"PCD 文件缺少 DATA 头：{path}")

    meta = {}
    for line in header_lines:
        parts = line.split()
        if len(parts) >= 2:
            meta[parts[0].upper()] = parts[1:]

    fields = [f.lower() for f in meta.get("FIELDS", [])]
    sizes = [int(s) for s in meta.get("SIZE", [])]
    types = meta.get("TYPE", [])
    counts = [int(c) for c in meta.get("COUNT", ["1"] * len(fields))]
    points_n = int(meta.get("POINTS", ["0"])[0])
    if points_n <= 0:
        width = int(meta.get("WIDTH", ["0"])[0])
        height = int(meta.get("HEIGHT", ["1"])[0])
        points_n = width * height

    if not fields or len(fields) != len(sizes) or len(fields) != len(types):
        raise ValueError(f"PCD 头字段定义不完整：{path}")

    try:
        ix = fields.index("x")
        iy = fields.index("y")
        iz = fields.index("z")
    except ValueError as exc:
        raise ValueError(f"PCD 文件未包含 x/y/z 坐标字段：{path} (FIELDS={fields})") from exc

    if points_n == 0:
        return np.empty((0, 3), dtype=np.float64)

    payload = raw[pos:]

    if data_mode == "ascii":
        text = payload.decode("ascii", errors="ignore")
        # 计算展开后的列索引（考虑 COUNT > 1）
        col_offsets = []
        cur = 0
        for c in counts:
            col_offsets.append(cur)
            cur += c
        cx, cy, cz = col_offsets[ix], col_offsets[iy], col_offsets[iz]
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            toks = line.split()
            if len(toks) <= max(cx, cy, cz):
                continue
            try:
                rows.append((float(toks[cx]), float(toks[cy]), float(toks[cz])))
            except ValueError:
                continue
        if not rows:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(rows, dtype=np.float64)

    if data_mode == "binary":
        dtype_fields = []
        for idx_f, (name, sz, tp, cnt) in enumerate(zip(fields, sizes, types, counts)):
            dt = _pcd_dtype(tp, sz)
            uname = f"f{idx_f}_{name}"
            if cnt == 1:
                dtype_fields.append((uname, dt))
            else:
                dtype_fields.append((uname, dt, (cnt,)))
        struct_dt = np.dtype(dtype_fields)
        row_bytes = struct_dt.itemsize
        actual_n = min(points_n, len(payload) // row_bytes)
        arr = np.frombuffer(payload, dtype=struct_dt, count=actual_n)
        x = np.asarray(arr[f"f{ix}_x"], dtype=np.float64)
        y = np.asarray(arr[f"f{iy}_y"], dtype=np.float64)
        z = np.asarray(arr[f"f{iz}_z"], dtype=np.float64)
        if x.ndim > 1:
            x, y, z = x[:, 0], y[:, 0], z[:, 0]
        return np.column_stack((x, y, z))

    if data_mode == "binary_compressed":
        if len(payload) < 8:
            raise ValueError(f"压缩 PCD 数据截断：{path}")
        comp_size, uncomp_size = struct.unpack("<II", payload[:8])
        comp_buf = payload[8 : 8 + comp_size]
        uncomp = lzf_decompress(comp_buf, uncomp_size)
        # PCL binary_compressed 采用按字段连续存放（Struct-of-Arrays）
        offset = 0
        cols = {}
        for idx_f, (name, sz, tp, cnt) in enumerate(zip(fields, sizes, types, counts)):
            dt = _pcd_dtype(tp, sz)
            block_bytes = points_n * sz * cnt
            if idx_f in (ix, iy, iz):
                vec = np.frombuffer(uncomp, dtype=dt, count=points_n * cnt, offset=offset)
                if cnt > 1:
                    vec = vec.reshape(points_n, cnt)[:, 0]
                cols[idx_f] = np.asarray(vec, dtype=np.float64)
            offset += block_bytes
        return np.column_stack((cols[ix], cols[iy], cols[iz]))

    raise ValueError(f"不支持的 PCD DATA 模式：{data_mode} ({path})")


def read_ply_xyz(path: Path) -> np.ndarray:
    """读取 PLY 文件（支持 ascii 和 binary_little_endian）。"""
    raw = path.read_bytes()
    pos = 0
    fmt = ""
    vertex_count = 0
    in_vertex = False
    props: List[Tuple[str, str]] = []

    while pos < len(raw):
        nl = raw.find(b"\n", pos)
        line_bytes = raw[pos:] if nl == -1 else raw[pos:nl]
        pos = len(raw) if nl == -1 else nl + 1
        line = line_bytes.decode("ascii", errors="ignore").strip()
        if line == "end_header":
            break
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1].lower()
        elif parts[0] == "element":
            in_vertex = len(parts) >= 3 and parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) >= 3 and parts[1] != "list":
            props.append((parts[1].lower(), parts[2].lower()))

    if vertex_count <= 0:
        return np.empty((0, 3), dtype=np.float64)

    names = [n for _, n in props]
    try:
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
    except ValueError as exc:
        raise ValueError(f"PLY 文件缺少 x/y/z 属性：{path}") from exc

    payload = raw[pos:]
    if fmt == "ascii":
        text = payload.decode("ascii", errors="ignore")
        rows = []
        for line in text.splitlines()[:vertex_count]:
            toks = line.strip().split()
            if len(toks) <= max(ix, iy, iz):
                continue
            rows.append((float(toks[ix]), float(toks[iy]), float(toks[iz])))
        return np.asarray(rows, dtype=np.float64)

    if fmt == "binary_little_endian":
        ply_map = {
            "char": "<i1",
            "int8": "<i1",
            "uchar": "<u1",
            "uint8": "<u1",
            "short": "<i2",
            "int16": "<i2",
            "ushort": "<u2",
            "uint16": "<u2",
            "int": "<i4",
            "int32": "<i4",
            "uint": "<u4",
            "uint32": "<u4",
            "float": "<f4",
            "float32": "<f4",
            "double": "<f8",
            "float64": "<f8",
        }
        dt = np.dtype([(f"p{i}_{n}", ply_map[t]) for i, (t, n) in enumerate(props)])
        actual_n = min(vertex_count, len(payload) // dt.itemsize)
        arr = np.frombuffer(payload, dtype=dt, count=actual_n)
        return np.column_stack(
            (
                np.asarray(arr[f"p{ix}_x"], dtype=np.float64),
                np.asarray(arr[f"p{iy}_y"], dtype=np.float64),
                np.asarray(arr[f"p{iz}_z"], dtype=np.float64),
            )
        )

    raise ValueError(f"暂不支持的 PLY 格式：{fmt}")


def read_text_xyz(path: Path) -> np.ndarray:
    """读取空格或逗号分隔的 XYZ/TXT/CSV 点云。"""
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    if not rows:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


def write_pcd_binary(path: Path, points: np.ndarray) -> None:
    """将 (N, 3) 点云保存为标准 binary float32 PCD（供模拟演练与单元测试使用）。"""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("write_pcd_binary 需要形状为 (N, 3) 的数组")
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(pts, dtype="<f4").tobytes())


def read_single_cloud_file(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".pcd":
        return read_pcd_xyz(path)
    if ext == ".ply":
        return read_ply_xyz(path)
    if ext in (".xyz", ".txt", ".csv"):
        return read_text_xyz(path)
    raise ValueError(f"不支持的点云文件扩展名：{path.suffix}")


def valid_return_mask(points: np.ndarray, min_range_m: float = 0.15, max_range_m: float = 150.0) -> np.ndarray:
    """过滤 NaN/Inf、原点 (0,0,0) 无效回波与超远噪点。"""
    if len(points) == 0:
        return np.zeros((0,), dtype=bool)
    finite = np.all(np.isfinite(points), axis=1)
    r2 = np.einsum("ij,ij->i", points, points)
    return finite & (r2 >= min_range_m * min_range_m) & (r2 <= max_range_m * max_range_m)


def discover_cloud_files(target: str | Path) -> List[Path]:
    """发现目标路径下的全部点云文件（支持单文件或递归目录）。"""
    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(f"找不到点云路径：{p}")
    if p.is_file():
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式：{p.name}（支持 {', '.join(SUPPORTED_EXTENSIONS)}）")
        return [p]

    files: List[Path] = []
    for root, _, filenames in os.walk(p):
        for fn in sorted(filenames):
            fp = Path(root) / fn
            if fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(fp)
    files.sort()
    if not files:
        raise FileNotFoundError(f"目录中没有找到任何点云文件（.pcd/.ply/.xyz）：{p}")
    return files


def load_cloud_source(
    target: str | Path,
    max_frames: int = 8,
    max_total_points: int = 1_500_000,
) -> LoadedCloud:
    """读取单个文件或文件夹内的多帧点云并合并。

    若目录内超过 max_frames 帧，均匀抽取中间代表帧（避开首尾刚启动/刚停止的抖动帧），
    保证计算迅速且回波统计具有代表性。
    """
    files = discover_cloud_files(target)
    if len(files) > max_frames:
        # 避开首尾各 1 帧（若总帧数足够多）
        pool = files[1:-1] if len(files) >= max_frames + 2 else files
        idxs = np.linspace(0, len(pool) - 1, max_frames, dtype=int)
        selected = [pool[i] for i in idxs]
    else:
        selected = files

    chunks: List[np.ndarray] = []
    raw_total = 0
    valid_total = 0
    used_paths: List[str] = []

    for fp in selected:
        pts = read_single_cloud_file(fp)
        raw_total += len(pts)
        mask = valid_return_mask(pts)
        valid_pts = pts[mask]
        valid_total += len(valid_pts)
        if len(valid_pts) > 0:
            chunks.append(valid_pts)
        used_paths.append(str(fp))
        if valid_total >= max_total_points:
            break

    if not chunks:
        return LoadedCloud(
            points=np.empty((0, 3), dtype=np.float64),
            raw_count=raw_total,
            valid_count=0,
            file_count=len(used_paths),
            source_paths=used_paths,
        )

    merged = np.vstack(chunks)
    if len(merged) > max_total_points:
        step = max(1, len(merged) // max_total_points)
        merged = merged[::step]

    return LoadedCloud(
        points=merged,
        raw_count=raw_total,
        valid_count=valid_total,
        file_count=len(used_paths),
        source_paths=used_paths,
    )
