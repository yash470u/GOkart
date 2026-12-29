"""Download and inspect official KCC Institute and AKTU logos for the report cover page."""

from __future__ import annotations

import io
import json
from pathlib import Path
import urllib.request
from PIL import Image


LOGOS_DIR = Path(__file__).resolve().parents[1] / "storage" / "artifacts" / "report_assets" / "logos"


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GOkart-Report/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def _fetch_wiki_image_url(title: str) -> str | None:
    for lang in ("en", "ta", "hi"):
        api = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&titles={urllib.request.quote(title)}"
            "&prop=imageinfo&iiprop=url&format=json"
        )
        try:
            data = json.loads(_fetch_bytes(api))
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                info = page.get("imageinfo")
                if info:
                    return info[0]["url"]
        except Exception:
            continue
    return None


def main() -> None:
    LOGOS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. KCC Institute Logo
    kcc_candidates = [
        "https://www.kccitm.edu.in/images/kcc-logo-new.webp",
        "https://www.kccitm.edu.in/images/logo.png",
        "https://www.kccitm.edu.in/assets/images/logo.png",
    ]
    kcc_saved = False
    for url in kcc_candidates:
        try:
            raw = _fetch_bytes(url)
            with Image.open(io.BytesIO(raw)) as im:
                out = LOGOS_DIR / "kcc_logo.png"
                im.convert("RGBA").save(out, format="PNG")
                print(f"[ok] KCC logo ({im.size}) from {url} -> {out}")
                kcc_saved = True
                break
        except Exception as exc:
            print(f"[warn] KCC candidate failed {url}: {exc}")

    # 2. AKTU Logo
    aktu_candidates = []
    wiki_url = _fetch_wiki_image_url("File:Dr._A.P.J._Abdul_Kalam_Technical_University_logo.png")
    if wiki_url:
        aktu_candidates.append(wiki_url)
    aktu_candidates.extend(
        [
            "https://upload.wikimedia.org/wikipedia/en/9/9b/Dr._A.P.J._Abdul_Kalam_Technical_University_logo.png",
            "https://recruitment.aktu.ac.in:8443/aktu-recruitment-portal/resources/images/h-logo.png",
        ]
    )
    aktu_saved = False
    for url in aktu_candidates:
        try:
            raw = _fetch_bytes(url)
            with Image.open(io.BytesIO(raw)) as im:
                out = LOGOS_DIR / "aktu_logo.png"
                im.convert("RGBA").save(out, format="PNG")
                print(f"[ok] AKTU logo ({im.size}) from {url} -> {out}")
                aktu_saved = True
                break
        except Exception as exc:
            print(f"[warn] AKTU candidate failed {url}: {exc}")

    if not kcc_saved or not aktu_saved:
        raise RuntimeError(f"Logo download incomplete: kcc={kcc_saved}, aktu={aktu_saved}")


if __name__ == "__main__":
    main()
