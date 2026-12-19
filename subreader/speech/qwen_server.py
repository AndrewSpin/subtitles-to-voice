"""CrispASR server (Qwen3-TTS): check, launch in a separate window, replacing an old server on the port."""

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from .qwen_config import QwenConfig


class CrispServer:
    def __init__(self, config: QwenConfig, log: Callable[[str], None] = print):
        self.cfg = config
        self.log = log
        self.url = f"http://127.0.0.1:{config.port}"
        self.proc: subprocess.Popen | None = None

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=self.cfg.probe_timeout_sec):
                return True
        except (OSError, urllib.error.URLError):
            return False

    def backend(self) -> str | None:
        """The model of the running server (the backend field in /v1/models) or None."""
        try:
            with urllib.request.urlopen(f"{self.url}/v1/models", timeout=self.cfg.probe_timeout_sec) as r:
                data = json.loads(r.read()).get("data") or [{}]
            return data[0].get("backend")
        except (OSError, ValueError, urllib.error.URLError, AttributeError, IndexError):
            return None

    def wanted_backend(self) -> str | None:
        a = self.cfg.server_args
        return a[a.index("--backend") + 1] if "--backend" in a[:-1] else None

    def stop_port_owner(self) -> None:
        """Close the process that listens on our port (Windows only)."""
        if os.name != "nt":
            return
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout.decode("cp866", "replace")
        for pid in set(re.findall(rf"127\.0\.0\.1:{self.cfg.port}\s+\S+\s+LISTENING\s+(\d+)", out)):
            subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        t0 = time.monotonic()
        while self.alive() and time.monotonic() - t0 < self.cfg.port_release_sec:
            time.sleep(0.3)

    def launch(self) -> None:
        exe = Path(os.path.expandvars(self.cfg.exe))
        if not exe.is_file():
            raise FileNotFoundError(exe)
        args = [str(exe), *self.cfg.server_args, "--server", "--port", str(self.cfg.port)]
        if self.cfg.voice_dir:
            args += ["--voice-dir", os.path.expandvars(self.cfg.voice_dir)]
        env = dict(os.environ)
        if self.cfg.max_frames:
            env["QWEN3_TTS_MAX_FRAMES"] = str(int(self.cfg.max_frames))
        kw = {"env": env}
        if os.name == "nt":  # a separate minimized window; the server outlives the program's exit
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 7  # SW_SHOWMINNOACTIVE
            kw |= {"startupinfo": si, "creationflags": subprocess.CREATE_NEW_CONSOLE}
        self.log("Qwen: запускаю сервер CrispASR (загрузка модели ~1 мин), пока озвучка Silero")
        self.proc = subprocess.Popen(args, cwd=str(exe.parent), **kw)
