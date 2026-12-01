"""One-click launcher that starts FastAPI and opens Google Chrome to the dashboard."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))


def _open_chrome(url: str) -> None:
    time.sleep(1.5)
    chrome_candidates = [
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ]
    for candidate in chrome_candidates:
        if candidate and Path(candidate).exists():
            subprocess.Popen([candidate, url])
            return
    webbrowser.open(url)


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"
    print("=" * 68)
    print("  Adaptive ViT Distillation — Edge Face-Access & Anti-Spoofing Demo")
    print(f"  Opening in Chrome: {url}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 68)
    threading.Thread(target=_open_chrome, args=(url,), daemon=True).start()
    uvicorn.run("app.server:app", host=host, port=port, reload=False, log_level="info")


if __name__ == "__main__":
    main()
