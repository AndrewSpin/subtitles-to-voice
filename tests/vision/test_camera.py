import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from subreader.vision.camera import CameraConfig, FrameReceiver, H264Decoder, server_command

CLIP = Path(__file__).resolve().parent.parent / "fixtures" / "camera" / "clip.h264"  # 30 frames 960x540


# --- scrcpy server settings and command ---

def test_camera_config_defaults():
    c = CameraConfig.from_dict({})
    assert c.camera_facing == "back"
    assert c.camera_size == "1920x1080"
    assert c.camera_fps == 60
    assert c.server_version == "5.1"


def test_camera_config_overrides():
    c = CameraConfig.from_dict({"camera_id": "2", "camera_fps": 30, "port": 30000})
    assert c.camera_id == "2"
    assert c.camera_fps == 30
    assert c.port == 30000


def test_server_command_raw_camera_stream():
    cmd = server_command(CameraConfig())
    assert cmd[:3] == ["CLASSPATH=/data/local/tmp/sub-reader-scrcpy.jar", "app_process", "/"]
    assert cmd[3:5] == ["com.genymobile.scrcpy.Server", "5.1"]
    for opt in ("tunnel_forward=true", "audio=false", "control=false", "raw_stream=true",
                "video_source=camera", "video_codec=h264", "camera_facing=back",
                "camera_size=1920x1080", "camera_fps=60"):
        assert opt in cmd


def test_server_command_camera_id_replaces_facing():
    # scrcpy forbids camera_id together with camera_facing
    cmd = server_command(CameraConfig(camera_id="0"))
    assert "camera_id=0" in cmd
    assert not any(a.startswith("camera_facing=") for a in cmd)


# --- H.264 decoder ---

def test_decoder_decodes_annexb_stream_in_chunks():
    data = CLIP.read_bytes()
    dec = H264Decoder()
    frames = []
    for i in range(0, len(data), 4096):  # data arrives from the socket in arbitrary chunks
        frames += dec.feed(data[i:i + 4096])
    frames += dec.flush()
    assert len(frames) == 30
    assert frames[0].shape == (540, 960, 3)
    assert frames[0].dtype == np.uint8


# --- receiver: reads the socket in the background, returns only the fresh frame ---

def _serve(data: bytes, chunk: int = 8192, delay: float = 0.0):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def run():
        conn, _ = srv.accept()
        for i in range(0, len(data), chunk):
            conn.sendall(data[i:i + chunk])
            if delay:
                time.sleep(delay)
        time.sleep(0.3)
        conn.close()
        srv.close()

    threading.Thread(target=run, daemon=True).start()
    return port


def test_receiver_yields_frames_with_receive_time():
    port = _serve(CLIP.read_bytes())
    sock = socket.create_connection(("127.0.0.1", port))
    rx = FrameReceiver(sock)
    rx.start()
    try:
        t_before = time.perf_counter()
        frame, t = rx.get(timeout=5)
        assert frame.shape == (540, 960, 3)
        assert t >= t_before - 1
    finally:
        rx.stop()


def test_receiver_skips_stale_frames_when_consumer_is_slow():
    port = _serve(CLIP.read_bytes())
    sock = socket.create_connection(("127.0.0.1", port))
    rx = FrameReceiver(sock)
    rx.start()
    try:
        rx.get(timeout=5)
        time.sleep(1.0)          # the consumer is "slow", the stream manages to arrive whole
        rx.get(timeout=5)
        assert rx.decoded >= 25  # almost everything was decoded
        assert rx.delivered == 2  # but only two were returned, old frames are skipped
    finally:
        rx.stop()


def test_receiver_get_returns_none_when_stream_ends():
    port = _serve(CLIP.read_bytes())
    sock = socket.create_connection(("127.0.0.1", port))
    rx = FrameReceiver(sock)
    rx.start()
    try:
        got = 0
        while rx.get(timeout=3) is not None:
            got += 1
        assert got >= 1
        assert rx.closed
    finally:
        rx.stop()
