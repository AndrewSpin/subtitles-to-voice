"""Protection of local pages (voicelab, qwenlab) from requests from foreign sites."""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from subreader.localguard import check_request


def test_check_request_rules():
    ok = {"Host": "127.0.0.1:8092"}
    assert check_request(ok, 8092, post=False) is None
    assert check_request({"Host": "localhost:8092", "Origin": "http://localhost:8092"}, 8092, post=False) is None
    assert check_request({"Host": "evil.example:8092"}, 8092, post=False)       # DNS rebinding
    assert check_request({"Host": "127.0.0.1:9999"}, 8092, post=False)          # a foreign port
    assert check_request({"Host": "127.0.0.1"}, 8092, post=False)               # no port
    assert check_request({**ok, "Origin": "https://evil.example"}, 8092, post=False)
    assert check_request({**ok, "Origin": "null"}, 8092, post=False)
    assert check_request(ok, 8092, post=True)                                   # POST without application/json
    assert check_request({**ok, "Content-Type": "text/plain"}, 8092, post=True)
    assert check_request({**ok, "Content-Type": "application/json; charset=utf-8"}, 8092, post=True) is None


@pytest.fixture(params=["voicelab", "qwenlab"])
def served(request):
    if request.param == "voicelab":
        from subreader.voicelab.__main__ import make_handler

        lab = SimpleNamespace(state=lambda: {"ok": 1}, save=lambda rows: None)
        post_path = "/api/characters"
    else:
        from subreader.qwenlab.__main__ import make_handler

        lab = SimpleNamespace(state=lambda: {"ok": 1}, clear_history=lambda: None)
        post_path = "/api/clear_history"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(lab))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], post_path
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, headers=None, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_get_own_host_allowed_foreign_refused(served):
    port, _ = served
    assert call(port, "GET", "/api/state")[0] == 200
    assert call(port, "GET", "/api/state", {"Host": f"localhost:{port}"})[0] == 200
    assert call(port, "GET", "/api/state", {"Host": "evil.example"})[0] == 403
    assert call(port, "GET", "/api/state", {"Origin": "https://evil.example"})[0] == 403


def test_post_needs_json_and_own_origin(served):
    port, path = served
    body = json.dumps({"characters": []})
    good = {"Content-Type": "application/json"}
    assert call(port, "POST", path, good, body)[0] == 200
    assert call(port, "POST", path, {"Content-Type": "text/plain"}, body)[0] == 403
    assert call(port, "POST", path, None, body)[0] == 403
    assert call(port, "POST", path, {**good, "Origin": "https://evil.example"}, body)[0] == 403
    assert call(port, "POST", path, {**good, "Host": "evil.example"}, body)[0] == 403


@pytest.mark.parametrize("lab", ["voicelab", "qwenlab"])
def test_pages_send_json_content_type(lab):
    from pathlib import Path

    import subreader

    page = (Path(subreader.__file__).parent / lab / "page.html").read_text(encoding="utf-8")
    posts = page.count('method: "POST"')
    assert posts and page.count('"Content-Type": "application/json"') == posts
