"""Generate dark-theme syntax-highlighted code screenshots (Figures 3.9-3.11 for report)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token


ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_DIR / "storage" / "artifacts" / "report_assets" / "screenshots"

TOKEN_COLORS = {
    Token.Keyword: (198, 120, 221),
    Token.Keyword.Namespace: (198, 120, 221),
    Token.Name.Function: (97, 175, 239),
    Token.Name.Class: (229, 192, 123),
    Token.Name.Decorator: (229, 192, 123),
    Token.String: (152, 195, 121),
    Token.Literal.String.Doc: (127, 132, 142),
    Token.Number: (209, 154, 102),
    Token.Comment: (117, 125, 140),
    Token.Operator: (86, 182, 194),
    Token.Name.Builtin: (229, 192, 123),
}


def _color_for_token(ttype) -> tuple[int, int, int]:
    curr = ttype
    while curr:
        if curr in TOKEN_COLORS:
            return TOKEN_COLORS[curr]
        curr = curr.parent
    return (220, 223, 228)


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\cour.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_code_slice(
    src_path: Path,
    start_line: int,
    end_line: int,
    header_title: str,
    out_path: Path,
) -> None:
    lines = src_path.read_text(encoding="utf-8").splitlines()
    snippet_lines = lines[start_line - 1 : end_line]
    snippet = "\n".join(snippet_lines)

    font = _load_font(15)
    title_font = _load_font(14)

    char_w = 9.2
    line_h = 22
    pad_x = 24
    gutter_w = 54
    header_h = 40
    max_cols = max((len(l) for l in snippet_lines), default=40)
    width = max(860, int(pad_x * 2 + gutter_w + (max_cols + 4) * char_w))
    height = header_h + len(snippet_lines) * line_h + 28

    img = Image.new("RGB", (width, height), (18, 22, 32))
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([0, 0, width, header_h], fill=(28, 34, 48))
    for i, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 20 + i * 20
        draw.ellipse([cx - 6, 14, cx + 6, 26], fill=col)
    draw.text((90, 11), header_title, font=title_font, fill=(171, 178, 191))

    # Draw line numbers and syntax-highlighted tokens
    lexer = PythonLexer()
    y = header_h + 14
    for idx, raw_line in enumerate(snippet_lines):
        ln_str = f"{start_line + idx:>3}"
        draw.text((pad_x, y), ln_str, font=font, fill=(92, 99, 112))
        x = float(pad_x + gutter_w)
        for ttype, val in lex(raw_line, lexer):
            val_clean = val.rstrip("\n")
            if not val_clean:
                continue
            color = _color_for_token(ttype)
            draw.text((x, y), val_clean, font=font, fill=color)
            x += draw.textlength(val_clean, font=font)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    render_code_slice(
        ROOT_DIR / "backend" / "app" / "ml" / "backbone.py",
        start_line=21,
        end_line=62,
        header_title="Figure 3.9 — backend/app/ml/backbone.py (ExpandableClassifierHead)",
        out_path=OUT_DIR / "fig_3_9_core_module_code.png",
    )
    render_code_slice(
        ROOT_DIR / "backend" / "app" / "ml" / "ewc.py",
        start_line=44,
        end_line=102,
        header_title="Figure 3.10 — backend/app/ml/ewc.py (Diagonal Fisher & EWC Penalty)",
        out_path=OUT_DIR / "fig_3_10_main_logic_code.png",
    )
    render_code_slice(
        ROOT_DIR / "backend" / "app" / "api" / "inference.py",
        start_line=35,
        end_line=84,
        header_title="Figure 3.11 — backend/app/api/inference.py (Live Predict API Endpoint)",
        out_path=OUT_DIR / "fig_3_11_api_endpoint_code.png",
    )
    print(f"[ok] Generated Figures 3.9-3.11 in {OUT_DIR}")


if __name__ == "__main__":
    main()
