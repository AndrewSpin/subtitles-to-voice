import http.server
import threading
import time
import urllib.parse

import cv2
import numpy as np
import pytest

from subreader.vision.ipcam import IpCamConfig, IpCamSource, MjpegSplitter


def jpeg(value: int) -> bytes:
    img = np.full((54, 96, 3), value, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def multipart(frames: list[bytes]) -> bytes:
    out = b""
    for f in frames:
        out += b"--Ba4oTvQMY8ew04N8dcnM\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(f) + f + b"\r\n"
    return out


def test_splitter_extracts_frames_from_arbitrary_chunks():
    data = multipart([jpeg(10), jpeg(100), jpeg(200)])
    sp = MjpegSplitter()
    got = []
    for i in range(0, len(data), 333):
        got += sp.feed(data[i:i + 333])
    assert len(got) == 3
    imgs = [cv2.imdecode(np.frombuffer(g, np.uint8), cv2.IMREAD_COLOR) for g in got]
    assert [int(i.mean()) // 10 for i in imgs] == [1, 10, 20]


def test_config_defaults_and_settings_from_dict():
    c = IpCamConfig.from_dict({"url": "http://10.0.0.5:8080", "settings": {"iso": 87}})
    assert c.url == "http://10.0.0.5:8080"
    assert c.settings == {"iso": 87}
    assert IpCamConfig().settings == {}


class _Handler(http.server.BaseHTTPRequestHandler):
    calls: list = []
    frames: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        _Handler.calls.append(self.path)
        if self.path.startswith("/settings/"):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Ok")
        elif self.path == "/video":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=Ba4oTvQMY8ew04N8dcnM")
            self.end_headers()
            for f in _Handler.frames:
                self.wfile.write(multipart([f]))
                self.wfile.flush()
                time.sleep(0.01)


@pytest.fixture
def server():
    _Handler.calls = []
    _Handler.frames = [jpeg(v) for v in range(0, 250, 10)]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_source_applies_settings_then_streams_frames(server):
    cfg = IpCamConfig(url=server, settings={"focusmode": "off", "focus_distance": 1.6})
    src = IpCamSource(cfg, log=lambda m: None)
    frames = []
    for frame, t in src:
        frames.append(frame)
    assert len(frames) >= 1
    assert frames[0].shape == (54, 96, 3)
    settings = [urllib.parse.unquote(c) for c in _Handler.calls if c.startswith("/settings/")]
    assert settings == ["/settings/focusmode?set=off", "/settings/focus_distance?set=1.6"]
    assert src.live


def test_source_unreachable_raises(server):
    src = IpCamSource(IpCamConfig(url="http://127.0.0.1:9", connect_timeout=1), log=lambda m: None)
    with pytest.raises(RuntimeError):
        next(iter(src))


def test_stream_closed_without_frames_is_an_error(server):
    # IP Webcam may close the stream at once (the old connection is not yet released) - that is a drop,
    # not the end of the video: reconnecting must reconnect
    _Handler.frames = []
    src = IpCamSource(IpCamConfig(url=server), log=lambda m: None)
    with pytest.raises(RuntimeError):
        list(src)
