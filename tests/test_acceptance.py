"""激光雷达来料验收工具端到端自动化测试。"""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lidar_check.analyzer import run_multi_lidar_acceptance, run_single_lidar_acceptance
from lidar_check.pcd_io import read_pcd_xyz, write_pcd_binary
from lidar_check.sample_generator import (
    _build_corridor_world,
    create_demo_multi_dataset,
    create_demo_single_dataset,
    simulate_sensor_scan,
)
from lidar_check.web_app import _render_standalone_html


def _lzf_compress_literal_only(data: bytes) -> bytes:
    """用纯字面量块封装 LZF 流，验证 binary_compressed 解析器。"""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        chunk = data[i : min(n, i + 32)]
        out.append(len(chunk) - 1)
        out.extend(chunk)
        i += len(chunk)
    return bytes(out)


class TestPcdIo(unittest.TestCase):
    def test_ascii_binary_and_compressed_pcd(self) -> None:
        pts = np.array(
            [
                [10.25, -1.5, 0.75],
                [12.0, 2.0, -0.5],
                [8.5, 0.0, 1.25],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. Binary
            p_bin = root / "test_bin.pcd"
            write_pcd_binary(p_bin, pts)
            got_bin = read_pcd_xyz(p_bin)
            np.testing.assert_allclose(got_bin, pts, atol=1e-5)

            # 2. ASCII
            p_asc = root / "test_asc.pcd"
            lines = [
                "VERSION 0.7",
                "FIELDS x y z intensity",
                "SIZE 4 4 4 4",
                "TYPE F F F F",
                "COUNT 1 1 1 1",
                f"WIDTH {len(pts)}",
                "HEIGHT 1",
                f"POINTS {len(pts)}",
                "DATA ascii",
            ]
            for row in pts:
                lines.append(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f} 128.0")
            p_asc.write_text("\n".join(lines) + "\n", encoding="ascii")
            got_asc = read_pcd_xyz(p_asc)
            np.testing.assert_allclose(got_asc, pts, atol=1e-5)

            # 3. Binary compressed (SoA layout)
            p_cmp = root / "test_cmp.pcd"
            soa = (
                np.ascontiguousarray(pts[:, 0], dtype="<f4").tobytes()
                + np.ascontiguousarray(pts[:, 1], dtype="<f4").tobytes()
                + np.ascontiguousarray(pts[:, 2], dtype="<f4").tobytes()
            )
            comp = _lzf_compress_literal_only(soa)
            hdr = (
                "VERSION 0.7\n"
                "FIELDS x y z\n"
                "SIZE 4 4 4\n"
                "TYPE F F F\n"
                "COUNT 1 1 1\n"
                f"WIDTH {len(pts)}\n"
                "HEIGHT 1\n"
                f"POINTS {len(pts)}\n"
                "DATA binary_compressed\n"
            ).encode("ascii")
            p_cmp.write_bytes(hdr + struct.pack("<II", len(comp), len(soa)) + comp)
            got_cmp = read_pcd_xyz(p_cmp)
            np.testing.assert_allclose(got_cmp, pts, atol=1e-5)


class TestAcceptancePipelines(unittest.TestCase):
    def test_single_healthy_passes_excellent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo = create_demo_single_dataset(td, scenario="healthy")
            rep = run_single_lidar_acceptance(
                warm_0deg_path=demo["warm_0deg"],
                warm_90roll_path=demo["warm_90roll"],
                cold_0deg_path=demo["cold_0deg"],
                lidar_name=str(demo["lidar_name"]),
                slice_x_m=float(demo["slice_x_m"]),
                true_width_m=float(demo["true_width_m"]),
                true_height_m=float(demo["true_height_m"]),
                generate_charts=True,
            )
            self.assertEqual(rep.overall_grade, "EXCELLENT", msg=rep.supplier_text)
            self.assertLess(abs(rep.details["single_eyz_mm_per_m"]), 0.4)
            self.assertGreater(len(rep.charts), 2)
            html_out = _render_standalone_html(rep)
            self.assertIn("data:image/png;base64,", html_out)

    def test_single_defective_recovers_strain_and_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo = create_demo_single_dataset(td, scenario="defective")
            rep = run_single_lidar_acceptance(
                warm_0deg_path=demo["warm_0deg"],
                warm_90roll_path=demo["warm_90roll"],
                cold_0deg_path=demo["cold_0deg"],
                lidar_name=str(demo["lidar_name"]),
                slice_x_m=float(demo["slice_x_m"]),
                true_width_m=float(demo["true_width_m"]),
                true_height_m=float(demo["true_height_m"]),
                generate_charts=False,
            )
            self.assertEqual(rep.overall_grade, "FAIL", msg=rep.supplier_text)
            # 注入了 Eyz = +2.10 mm/m，90° 侧躺还原单机值应在 1.6~2.6 mm/m（误差容限 ±0.5）
            self.assertAlmostEqual(abs(rep.details["single_eyz_mm_per_m"]), 2.1, delta=0.5)
            by_key = {it.key: it for it in rep.items}
            self.assertEqual(by_key["roll_strain"].status, "FAIL")
            self.assertEqual(by_key["tape_width"].status, "FAIL")
            self.assertEqual(by_key["tape_height"].status, "FAIL")
            self.assertEqual(by_key["wall_bow"].status, "FAIL")
            self.assertEqual(by_key["thermal_drift"].status, "FAIL")

    def test_single_forgetting_roll_triggers_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo = create_demo_single_dataset(td, scenario="healthy")
            # 故意把未旋转的 0° 扫描传给 roll90，检验防误操作拦截
            rep = run_single_lidar_acceptance(
                warm_0deg_path=demo["warm_0deg"],
                warm_90roll_path=demo["warm_0deg"],
                generate_charts=False,
            )
            by_key = {it.key: it for it in rep.items}
            self.assertEqual(by_key["roll_strain"].status, "WARN")
            self.assertEqual(rep.overall_grade, "INCOMPLETE")

    def test_pure_isotropic_scale_caught_by_tape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            world = _build_corridor_world(length_m=12.0, width_m=4.200, height_m=3.200, seed=55)
            # 仅横竖等比放大 +2.5 mm/m，无任何斜拉歪斜
            strain = np.diag([0.0, 2.5, 2.5])
            p0 = simulate_sensor_scan(world, sensor_roll_deg=0.0, strain_mm_per_m=strain, noise_sigma_mm=8.0, seed=56)
            p90 = simulate_sensor_scan(world, sensor_roll_deg=90.0, strain_mm_per_m=strain, noise_sigma_mm=8.0, seed=57)
            write_pcd_binary(root / "w0.pcd", p0)
            write_pcd_binary(root / "w90.pcd", p90)

            rep = run_single_lidar_acceptance(
                warm_0deg_path=root / "w0.pcd",
                warm_90roll_path=root / "w90.pcd",
                slice_x_m=9.0,
                true_width_m=4.200,
                true_height_m=3.200,
                generate_charts=False,
            )
            by_key = {it.key: it for it in rep.items}
            self.assertEqual(by_key["roll_strain"].status, "EXCELLENT")
            self.assertEqual(by_key["tape_width"].status, "FAIL")
            self.assertEqual(by_key["tape_height"].status, "FAIL")
            self.assertAlmostEqual(by_key["tape_width"].raw_value, 2.5, delta=0.4)
            self.assertEqual(rep.overall_grade, "FAIL")

    def test_multi_3units_isolates_culprit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            demo = create_demo_multi_dataset(td)
            units = [(u["name"], u["path"]) for u in demo["units"]]
            rep = run_multi_lidar_acceptance(units=units, reference_index=None, generate_charts=True)
            self.assertEqual(rep.overall_grade, "FAIL", msg=rep.supplier_text)
            self.assertEqual(rep.details["suspect_units"], ["新机C(带畸变)"])
            self.assertIn("multi_matrix", rep.charts)

    def test_web_api_end_to_end_and_chinese_html_export(self) -> None:
        import json
        import threading
        import time
        import urllib.request
        from http.server import ThreadingHTTPServer

        from lidar_check.web_app import AcceptanceHandler, _find_free_port

        port = _find_free_port(0)
        srv = ThreadingHTTPServer(("127.0.0.1", port), AcceptanceHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        try:
            page = urllib.request.urlopen(base + "/").read().decode("utf-8")
            self.assertIn("激光雷达来料精度验收工具", page)

            def post(endpoint: str, body: dict) -> dict:
                req = urllib.request.Request(
                    base + endpoint,
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                return json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

            demo = post("/api/demo", {"kind": "defective"})
            self.assertTrue(demo["ok"])
            job = post("/api/run-single", demo["data"])
            self.assertTrue(job["ok"])
            jid = job["job_id"]
            st = {}
            for _ in range(150):
                st = json.loads(urllib.request.urlopen(f"{base}/api/job/{jid}").read().decode("utf-8"))
                if st["status"] in ("done", "error"):
                    break
                time.sleep(0.15)
            self.assertEqual(st.get("status"), "done", msg=str(st))
            self.assertEqual(st["report"]["overall_grade"], "FAIL")
            self.assertEqual(len(st["report"]["charts"]), 4)
            # 验证含中文设备名下载离线 HTML 报告不会触发 HTTP header latin-1 异常
            resp = urllib.request.urlopen(f"{base}/api/export-html/{jid}")
            cd = resp.headers.get("Content-Disposition", "")
            self.assertIn("filename*=UTF-8''", cd)
            exported = resp.read().decode("utf-8")
            self.assertIn("data:image/png;base64,", exported)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
