"""Protection of local web pages (voicelab, qwenlab) from foreign sites in the browser.

The servers listen only on 127.0.0.1, but the user's browser can send them a request from any
page (CSRF) or under a foreign name pointing to 127.0.0.1 (DNS rebinding). So a request is
accepted only if Host is our address, Origin (if present) is ours too, and POST
carries Content-Type: application/json (the browser first checks cross-origin JSON with a
preflight request, which the servers do not answer).
"""


def allowed_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def check_request(headers, port: int, post: bool) -> str | None:
    """None - the request is acceptable, otherwise the reason for refusal (for the 403 response)."""
    hosts = allowed_hosts(port)
    if (headers.get("Host") or "").lower() not in hosts:
        return "чужой Host"
    origin = headers.get("Origin")
    if origin is not None and origin.lower() not in {f"http://{h}" for h in hosts}:
        return "чужой Origin"
    if post:
        ctype = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return "нужен Content-Type: application/json"
    return None
