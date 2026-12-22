import shutil
import ssl
import urllib.request

import certifi


def download(cfg: dict) -> None:
    """Fetch missing raw files. TLS is verified against certifi, because Windows
    may lack the root certificate that files.grouplens.org uses."""
    ctx = ssl.create_default_context(cafile=certifi.where())
    cfg["raw_dir"].mkdir(parents=True, exist_ok=True)
    for name, url in cfg["files"].items():
        dest = cfg["raw_dir"] / name
        if dest.exists():
            continue
        print(f"downloading {url}", flush=True)
        part = dest.with_name(dest.name + ".part")
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
            expected = r.headers["Content-Length"]
        if expected and part.stat().st_size != int(expected):
            raise OSError(f"incomplete download: {name}")
        part.replace(dest)
