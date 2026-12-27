"""使用 Chrome DevTools Protocol 驱动本机无头浏览器，截取三个验收页面。

用法：python -m scripts.capture_screenshots
前置：本地已启动 `streamlit run app.py --server.port 8501`
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote

import websocket

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "screenshots"
BASE = "http://127.0.0.1:8501"
PORT = 9222

BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

SHOTS = [
    {
        "name": "01_streamlit_主页面.png",
        "url": f"{BASE}/?page=chat&demo=1",
        "width": 1600,
        "height": 1750,
        "wait": 30,
    },
    {
        "name": "02_RAG知识库对话记录.png",
        "url": f"{BASE}/?page=records&demo=3",
        "width": 1600,
        "height": 2000,
        "wait": 30,
    },
    {
        "name": "03_向量知识库_embedding_metadata.png",
        "url": f"{BASE}/?page=vectors",
        "width": 1600,
        "height": 2150,
        "wait": 30,
    },
]


class CDP:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self._id = 0

    def call(self, method: str, **params):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self._id:
                if "error" in msg:
                    raise RuntimeError(f"{method} 失败：{msg['error']}")
                return msg.get("result", {})

    def close(self) -> None:
        self.ws.close()


def launch_browser() -> subprocess.Popen:
    exe = next((p for p in BROWSERS if Path(p).exists()), None)
    if not exe:
        raise RuntimeError("未找到 Chrome/Edge 可执行文件")
    profile = Path(tempfile.mkdtemp(prefix="shot-profile-"))
    args = [
        exe,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        f"--remote-debugging-port={PORT}",
        f"--user-data-dir={profile}",
        "--window-size=1600,1200",
        "about:blank",
    ]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(40):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/version", timeout=1).read()
            return proc
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("浏览器调试端口未就绪")


def new_target() -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/json/new?{quote('about:blank', safe='')}", method="PUT"
    )
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def close_target(target_id: str) -> None:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/close/{target_id}", timeout=5).read()
    except Exception:
        pass


def main_text(cdp: CDP) -> str:
    result = cdp.call(
        "Runtime.evaluate",
        expression=(
            "(() => {const el = document.querySelector('[data-testid=\"stMain\"]')"
            " || document.querySelector('section.main');"
            " return el ? el.innerText : '';})()"
        ),
        returnByValue=True,
    )
    return str(result.get("result", {}).get("value", ""))


def wait_rendered(cdp: CDP, seconds: float) -> None:
    """等待 Streamlit 完成渲染（含自动演示引发的 rerun），再额外等待图表动画。"""
    deadline = time.time() + seconds
    stable = 0
    last = -1
    while time.time() < deadline:
        time.sleep(1.0)
        body = main_text(cdp)
        current = len(body)
        ready = current > 500 and "正在" not in body and "Please wait" not in body
        if ready and current == last:
            stable += 1
            if stable >= 2:
                time.sleep(2.5)
                return
        else:
            stable = 0
        last = current
    time.sleep(2)


def page_height(cdp: CDP) -> int:
    result = cdp.call(
        "Runtime.evaluate",
        expression=(
            "(() => {const el = document.querySelector('[data-testid=\"stMainBlockContainer\"]')"
            " || document.querySelector('.block-container');"
            " if (!el) return 0;"
            " const r = el.getBoundingClientRect();"
            " return Math.ceil(r.bottom + window.scrollY + 12);})()"
        ),
        returnByValue=True,
    )
    return int(result.get("result", {}).get("value") or 0)


def shoot(shot: dict) -> Path:
    target = new_target()
    cdp = CDP(target["webSocketDebuggerUrl"])
    try:
        cdp.call("Page.enable")
        cdp.call(
            "Emulation.setDeviceMetricsOverride",
            width=shot["width"],
            height=shot["height"],
            deviceScaleFactor=2,
            mobile=False,
        )
        cdp.call("Page.navigate", url=shot["url"])
        wait_rendered(cdp, shot["wait"])

        # 按实际内容高度调整视口，避免截图出现大片空白
        for _ in range(2):
            height = max(620, min(page_height(cdp), 3600))
            cdp.call(
                "Emulation.setDeviceMetricsOverride",
                width=shot["width"],
                height=height,
                deviceScaleFactor=2,
                mobile=False,
            )
            time.sleep(1.2)

        data = cdp.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)
        path = OUT_DIR / shot["name"]
        path.write_bytes(base64.b64decode(data["data"]))
        return path
    finally:
        cdp.close()
        close_target(target["id"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or [s["name"][:2] for s in SHOTS]
    shots = [s for s in SHOTS if s["name"][:2] in wanted]
    proc = launch_browser()
    try:
        for shot in shots:
            path = shoot(shot)
            print(f"已保存：{path.name}（{path.stat().st_size // 1024} KB）")
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
