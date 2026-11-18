"""Small stdlib HTTP helpers (no extra dependencies)."""
from __future__ import annotations

import urllib.error
import urllib.request


def http_request(url: str, method: str = "GET", timeout: float = 5.0) -> tuple[int, str]:
    """Return (status, body). Status 0 means connection error / timeout."""
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, TimeoutError):
        return 0, ""
