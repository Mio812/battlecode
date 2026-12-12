"""Ladder helper on top of the toolkit's own API client (the stored key is used internally, never printed).

Run with the toolkit's interpreter:
  ~/AppData/Roaming/uv/tools/unswbc/Scripts/python.exe ladder.py subs | team | battles [N] | battle ID | replay ID
"""
import json
import re
import sys

from unswbc import api, auth

KEY_RE = re.compile(r"bc_[A-Za-z0-9_-]+")


def call(path, method="GET", body=None):
    return api.request(path, key=auth.key(), method=method, **({"body": body} if body is not None else {}))


def download_replay(game_id, dest):
    """GET /battles/:id/replay answers with a redirect to a signed link: follow it WITHOUT our key
    (urllib would forward the Authorization header, which the docs say must not happen)."""
    import urllib.error
    import urllib.request

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    req = urllib.request.Request(api.url(f"/battles/{game_id}/replay"),
                                 headers={"Authorization": f"Bearer {auth.key()}", "Origin": api.server(),
                                          "User-Agent": "unswbc-analysis"})
    try:
        urllib.request.build_opener(_NoRedirect).open(req, timeout=60)
        raise RuntimeError("expected a redirect")
    except urllib.error.HTTPError as err:
        if err.code not in (301, 302, 303, 307, 308):
            raise
        location = err.headers["Location"]
    with urllib.request.urlopen(urllib.request.Request(location, headers={"User-Agent": "unswbc-analysis"}),
                                timeout=120) as resp:
        data = resp.read()
    with open(dest, "wb") as fh:
        fh.write(data)
    return len(data)


def show(obj):
    print(KEY_RE.sub("bc_***redacted***", json.dumps(obj, indent=1, ensure_ascii=False)[:6000]))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "team"
    if cmd == "subs":
        data = call("/submissions")
        rows = data.get("submissions", data) if isinstance(data, dict) else data
        for s in rows:
            print({k: s.get(k) for k in ("id", "version", "name", "state", "status", "language",
                                            "wins", "draws", "losses", "createdAt", "created_at")
                   if k in s})
    elif cmd == "team":
        show(call("/team"))
    elif cmd == "battles":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        show(call(f"/battles?limit={n}"))
    elif cmd == "battle":
        show(call(f"/battles/{sys.argv[2]}"))
    else:
        print("unknown command", cmd)


if __name__ == "__main__":
    main()
