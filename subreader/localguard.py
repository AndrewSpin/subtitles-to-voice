"""Защита локальных веб-страниц (voicelab, qwenlab) от чужих сайтов в браузере.

Серверы слушают только 127.0.0.1, но браузер пользователя может послать на них запрос с любой
страницы (CSRF) или по чужому имени, указывающему на 127.0.0.1 (DNS rebinding). Поэтому
запрос принимается, только если Host — наш адрес, Origin (если есть) — тоже наш, а POST
идёт с Content-Type: application/json (кросс-доменный JSON браузер сначала проверяет
preflight-запросом, на который серверы не отвечают).
"""


def allowed_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def check_request(headers, port: int, post: bool) -> str | None:
    """None — запрос допустим, иначе причина отказа (для ответа 403)."""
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
