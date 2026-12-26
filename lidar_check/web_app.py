"""本地桌面/浏览器 GUI 后端服务（纯 Python 标准库，无 Flask/FastAPI 额外依赖）。

能力：
- 提供静态前端页面 (web/index.html)
- /api/browse-folder : 调起本机原生系统文件夹选择框（Windows/macOS/Linux tkinter）
- /api/demo          : 一键生成“健康雷达”或“故障雷达”模拟点云目录并填回界面
- /api/run-single    : 后台线程执行单机自检并实时推送进度
- /api/run-multi     : 后台线程执行多机并排互检并实时推送进度
- /api/job/<id>      : 轮询进度与完整报告
- /api/export-html/<id> : 导出单文件离线 HTML 体检归档报告（含全部内嵌高清图）
- /api/shutdown      : 界面安全退出服务
"""

from __future__ import annotations

import html
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import quote, urlparse

from . import __version__
from .analyzer import AcceptanceReport, run_multi_lidar_acceptance, run_single_lidar_acceptance
from .sample_generator import create_demo_multi_dataset, create_demo_single_dataset


APP_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = APP_ROOT / "web"

_JOBS_LOCK = threading.Lock()
_JOBS: Dict[str, dict] = {}
_DEMO_ROOT = Path(tempfile.gettempdir()) / "lidar_acceptance_check_demos"


def _pick_folder_native(title: str = "请选择点云文件夹") -> Optional[str]:
    """调用系统原生文件夹选择框（优先 tkinter，兼容 Windows/macOS/Linux）。"""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askdirectory(title=title, mustexist=True)
        root.destroy()
        return selected or ""
    except Exception:
        return None


def _pick_file_or_folder_native(mode: str, title: str) -> Optional[str]:
    if mode == "file":
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            selected = filedialog.askopenfilename(
                title=title,
                filetypes=[("点云文件", "*.pcd *.ply *.xyz *.txt *.csv"), ("所有文件", "*.*")],
            )
            root.destroy()
            return selected or ""
        except Exception:
            return None
    return _pick_folder_native(title)


def _render_standalone_html(report: AcceptanceReport) -> str:
    """将完整报告导出为单文件离线 HTML（含内嵌图片，方便按雷达序列号归档）。"""
    grade_colors = {
        "EXCELLENT": ("#065f46", "#d1fae5", "#10b981"),
        "ACCEPTABLE": ("#92400e", "#fef3c7", "#f59e0b"),
        "FAIL": ("#991b1b", "#fee2e2", "#ef4444"),
        "INCOMPLETE": ("#334155", "#e2e8f0", "#64748b"),
    }
    fg, bg, bd = grade_colors.get(report.overall_grade, ("#334155", "#f1f5f9", "#64748b"))
    status_badge = {
        "EXCELLENT": ("优质", "#065f46", "#d1fae5"),
        "ACCEPTABLE": ("合格", "#92400e", "#fef3c7"),
        "FAIL": ("超标·拒收", "#991b1b", "#fee2e2"),
        "WARN": ("需复核", "#9a3412", "#ffedd5"),
        "SKIP": ("未测", "#475569", "#f1f5f9"),
    }

    rows_html = []
    for it in report.items:
        st_txt, st_fg, st_bg = status_badge.get(it.status, (it.status, "#334155", "#f1f5f9"))
        rows_html.append(
            f"""
            <tr>
              <td style="font-weight:600">{html.escape(it.title)}</td>
              <td><span style="display:inline-block;padding:2px 10px;border-radius:999px;font-weight:700;font-size:12px;color:{st_fg};background:{st_bg}">{html.escape(st_txt)}</span></td>
              <td style="font-family:Consolas,monospace">{html.escape(it.value_text)}</td>
              <td style="color:#475569;font-size:13px">{html.escape(it.threshold_text)}</td>
            </tr>"""
        )

    charts_html = []
    for _, uri in report.charts.items():
        charts_html.append(f'<div style="margin:16px 0;text-align:center"><img src="{uri}" style="max-width:100%;border:1px solid #e2e8f0;border-radius:10px"/></div>')

    warn_html = ""
    if report.warnings:
        w_items = "".join(f"<li>{html.escape(w)}</li>" for w in report.warnings)
        warn_html = f'<div style="background:#fff7ed;border:1px solid #fdba74;border-radius:10px;padding:12px 16px;margin:16px 0;color:#9a3412"><strong>注意事项：</strong><ul style="margin:6px 0 0 18px">{w_items}</ul></div>'

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>激光雷达来料验收报告 - {html.escape(report.lidar_name)}</title>
<style>
  body {{ font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:28px; }}
  .wrap {{ max-width:980px; margin:0 auto; background:#fff; border-radius:14px; padding:28px 32px; box-shadow:0 4px 24px rgba(15,23,42,.08); }}
  table {{ width:100%; border-collapse:collapse; margin:16px 0; }}
  th, td {{ border-bottom:1px solid #e2e8f0; padding:10px 12px; text-align:left; vertical-align:top; }}
  th {{ background:#f1f5f9; font-size:13px; color:#334155; }}
  pre {{ background:#f8fafc; border:1px solid #cbd5e1; border-radius:10px; padding:14px; white-space:pre-wrap; font-family:Consolas,"Microsoft YaHei",monospace; font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1 style="margin:0 0 6px 0;font-size:22px">激光雷达来料精度验收报告</h1>
  <div style="color:#64748b;font-size:13px;margin-bottom:18px">设备：{html.escape(report.lidar_name)} · 检测时间：{html.escape(report.created_at)} · 坐标系：{html.escape(report.coord_note)} · 工具版本 v{__version__}</div>
  <div style="background:{bg};border:2px solid {bd};border-radius:12px;padding:16px 20px;color:{fg};margin-bottom:18px">
    <div style="font-size:20px;font-weight:800;margin-bottom:6px">{html.escape(report.overall_title)}</div>
    <div style="font-size:14px;line-height:1.6">{html.escape(report.overall_summary)}</div>
    <div style="font-size:14px;margin-top:8px;font-weight:600">处理建议：{html.escape(report.recommendation)}</div>
  </div>
  {warn_html}
  <h2 style="font-size:17px;margin-top:22px">一、逐项体检明细</h2>
  <table>
    <thead><tr><th>检查项</th><th>判定</th><th>实测值</th><th>验收标准</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
  <h2 style="font-size:17px;margin-top:24px">二、可视化诊断图</h2>
  {''.join(charts_html) if charts_html else '<p style="color:#64748b">无图表</p>'}
  <h2 style="font-size:17px;margin-top:24px">三、可直接转发供应商的纯文本结论</h2>
  <pre>{html.escape(report.supplier_text)}</pre>
</div>
</body>
</html>"""


class AcceptanceHandler(BaseHTTPRequestHandler):
    server_version = f"LidarAcceptance/{__version__}"

    def log_message(self, format: str, *args) -> None:
        # 保持终端清爽，不刷屏 HTTP 访问日志
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            index_file = WEB_DIR / "index.html"
            if not index_file.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                return
            data = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/health":
            self._send_json({"ok": True, "version": __version__, "platform": sys.platform})
            return

        if path.startswith("/api/job/"):
            job_id = path.split("/api/job/", 1)[1].strip("/")
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if job is None:
                self._send_json({"ok": False, "error": "任务不存在"}, status=404)
                return
            payload = {
                "ok": True,
                "status": job["status"],
                "progress": job["progress"],
                "message": job["message"],
                "error": job["error"],
                "report": job["report"].to_json_dict() if job["report"] is not None else None,
            }
            self._send_json(payload)
            return

        if path.startswith("/api/export-html/"):
            job_id = path.split("/api/export-html/", 1)[1].strip("/")
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if job is None or job["report"] is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Report not ready")
                return
            report: AcceptanceReport = job["report"]
            html_bytes = _render_standalone_html(report).encode("utf-8")
            ascii_safe = "".join(c if (c.isascii() and (c.isalnum() or c in "-_")) else "_" for c in report.lidar_name)
            ascii_safe = ascii_safe.strip("_")[:40] or "lidar"
            utf8_safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in report.lidar_name).strip("_")[:48] or "lidar"
            fname_ascii = f"lidar_report_{ascii_safe}.html"
            fname_utf8 = quote(f"雷达验收报告_{utf8_safe}.html", safe="")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header(
                "Content-Disposition",
                f'attachment; filename="{fname_ascii}"; filename*=UTF-8\'\'{fname_utf8}',
            )
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"请求 JSON 无效：{exc}"}, status=400)
            return

        if path == "/api/browse":
            mode = body.get("mode", "folder")
            title = body.get("title", "请选择点云文件夹或文件")
            chosen = _pick_file_or_folder_native(mode=mode, title=title)
            if chosen is None:
                self._send_json(
                    {"ok": False, "error": "当前系统未安装图形文件对话框 (tkinter)，请直接粘贴文件夹路径。"}
                )
                return
            self._send_json({"ok": True, "path": chosen})
            return

        if path == "/api/demo":
            kind = body.get("kind", "healthy")
            try:
                if kind in ("healthy", "defective"):
                    target = _DEMO_ROOT / f"single_{kind}"
                    if target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    data = create_demo_single_dataset(target, scenario=kind)
                    self._send_json({"ok": True, "kind": kind, "data": data})
                    return
                if kind == "multi":
                    target = _DEMO_ROOT / "multi_3units"
                    if target.exists():
                        shutil.rmtree(target, ignore_errors=True)
                    data = create_demo_multi_dataset(target)
                    self._send_json({"ok": True, "kind": kind, "data": data})
                    return
                self._send_json({"ok": False, "error": f"未知演练类型：{kind}"}, status=400)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"生成模拟样本失败：{exc}"}, status=500)
            return

        if path == "/api/run-single":
            warm0 = str(body.get("warm_0deg") or "").strip()
            roll90 = str(body.get("warm_90roll") or "").strip()
            cold0 = str(body.get("cold_0deg") or "").strip() or None
            lidar_name = str(body.get("lidar_name") or "待测新雷达").strip()

            def _opt_float(val) -> Optional[float]:
                if val is None or str(val).strip() == "":
                    return None
                return float(val)

            try:
                slice_x = float(body.get("slice_x_m") or 9.0)
                true_w = _opt_float(body.get("true_width_m"))
                true_h = _opt_float(body.get("true_height_m"))
            except ValueError:
                self._send_json({"ok": False, "error": "卷尺距离或切片深度请输入合法数字（单位：米，例如 4.215）。"}, status=400)
                return

            if not warm0 or not roll90:
                self._send_json({"ok": False, "error": "请至少选择【02 热态 0° 正放】和【03 热态 90° 侧躺】两个点云路径。"}, status=400)
                return

            job_id = uuid.uuid4().hex[:12]
            with _JOBS_LOCK:
                _JOBS[job_id] = {"status": "running", "progress": 2, "message": "已提交单机自检任务...", "error": None, "report": None}

            def worker() -> None:
                def on_prog(pct: int, msg: str) -> None:
                    with _JOBS_LOCK:
                        _JOBS[job_id]["progress"] = pct
                        _JOBS[job_id]["message"] = msg

                try:
                    rep = run_single_lidar_acceptance(
                        warm_0deg_path=warm0,
                        warm_90roll_path=roll90,
                        cold_0deg_path=cold0,
                        lidar_name=lidar_name,
                        slice_x_m=slice_x,
                        true_width_m=true_w,
                        true_height_m=true_h,
                        progress_cb=on_prog,
                        generate_charts=True,
                    )
                    with _JOBS_LOCK:
                        _JOBS[job_id]["status"] = "done"
                        _JOBS[job_id]["progress"] = 100
                        _JOBS[job_id]["message"] = "体检完成"
                        _JOBS[job_id]["report"] = rep
                except Exception as exc:
                    traceback.print_exc()
                    with _JOBS_LOCK:
                        _JOBS[job_id]["status"] = "error"
                        _JOBS[job_id]["error"] = str(exc)
                        _JOBS[job_id]["message"] = f"执行失败：{exc}"

            threading.Thread(target=worker, daemon=True).start()
            self._send_json({"ok": True, "job_id": job_id})
            return

        if path == "/api/run-multi":
            raw_units = body.get("units") or []
            ref_idx = body.get("reference_index")
            if ref_idx is not None and str(ref_idx).strip() != "":
                ref_idx = int(ref_idx)
            else:
                ref_idx = None

            clean_units = []
            for idx, item in enumerate(raw_units):
                p = str(item.get("path") or "").strip()
                n = str(item.get("name") or f"雷达{idx + 1}").strip()
                if p:
                    clean_units.append((n, p))

            if len(clean_units) < 2:
                self._send_json({"ok": False, "error": "多机互检至少需要填入 2 台雷达的点云路径。"}, status=400)
                return

            job_id = uuid.uuid4().hex[:12]
            with _JOBS_LOCK:
                _JOBS[job_id] = {"status": "running", "progress": 2, "message": "已提交多机并排互检任务...", "error": None, "report": None}

            def worker_multi() -> None:
                def on_prog(pct: int, msg: str) -> None:
                    with _JOBS_LOCK:
                        _JOBS[job_id]["progress"] = pct
                        _JOBS[job_id]["message"] = msg

                try:
                    rep = run_multi_lidar_acceptance(
                        units=clean_units,
                        reference_index=ref_idx,
                        progress_cb=on_prog,
                        generate_charts=True,
                    )
                    with _JOBS_LOCK:
                        _JOBS[job_id]["status"] = "done"
                        _JOBS[job_id]["progress"] = 100
                        _JOBS[job_id]["message"] = "多机互检完成"
                        _JOBS[job_id]["report"] = rep
                except Exception as exc:
                    traceback.print_exc()
                    with _JOBS_LOCK:
                        _JOBS[job_id]["status"] = "error"
                        _JOBS[job_id]["error"] = str(exc)
                        _JOBS[job_id]["message"] = f"执行失败：{exc}"

            threading.Thread(target=worker_multi, daemon=True).start()
            self._send_json({"ok": True, "job_id": job_id})
            return

        if path == "/api/shutdown":
            self._send_json({"ok": True, "message": "正在退出服务..."})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def _find_free_port(preferred: int = 18765) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
            except OSError:
                continue
    return 0


def _open_desktop_window(url: str) -> None:
    """优先用 Edge/Chrome --app 模式打开纯净桌面窗口，否则调用系统默认浏览器。"""
    if sys.platform.startswith("win"):
        edge_candidates = [
            Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", "")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", "")) / "Google/Chrome/Application/chrome.exe",
            Path(os.environ.get("LocalAppData", "")) / "Google/Chrome/Application/chrome.exe",
        ]
        for exe in edge_candidates:
            if exe.is_file():
                try:
                    subprocess.Popen(
                        [str(exe), f"--app={url}", "--window-size=1280,880"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
                except Exception:
                    pass
    webbrowser.open(url)


def launch_gui(host: str = "127.0.0.1", port: Optional[int] = None, open_browser: bool = True) -> None:
    """启动本地 GUI 服务并自动打开桌面应用窗口。"""
    actual_port = port if port else _find_free_port(18765)
    server = ThreadingHTTPServer((host, actual_port), AcceptanceHandler)
    url = f"http://{host}:{actual_port}"
    print("=" * 64)
    print(f"  激光雷达来料验收工具 v{__version__} 已启动！")
    print(f"  界面地址：{url}")
    print("  提示：如窗口未自动弹出，可复制上方网址到浏览器打开。")
    print("  关闭本黑色控制台窗口（或在界面右上角点“退出工具”）即可结束程序。")
    print("=" * 64, flush=True)

    if open_browser:
        threading.Timer(0.4, _open_desktop_window, args=(url,)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("程序已安全退出。")
