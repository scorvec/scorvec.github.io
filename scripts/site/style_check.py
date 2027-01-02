"""The site's style rules, checked over the pages and the shared stylesheets (CI: lint.yml; the pre-commit hook).

The one palette and type scale live in assets/site.css (html:root, the site tokens), first in every head, and the
pages draw on them:

  - a page does not redefine a site token (--bg, --panel, --surface, --ink, --ink2, --muted, --rule, --edge, --serif,
    --sans) at :root / html / body; a dark page's own theme (a block whose --bg is dark, or a selector naming its
    theme) is the exception, and a theme accent (--accent*) is set on html:root only, as outlook.css does;
  - a dark page's theme sets every colour the site's type layer reads (DARK_SET), its text tokens at 4.5:1 on its
    --bg, so no site rule falls back to a light-theme grey on the dark ground;
  - no inline h1 rule carries a literal size: a title is var(--t-h1), var(--t-h1-compact) or var(--t-hero);
  - the site stylesheet precedes every other stylesheet and style block in the head (apply_chrome.css_first);
  - every text token reads at 4.5:1 on the surfaces it is used on (WCAG AA), computed from the tokens themselves;
  - no font-size under 14 px (0.875rem) in a page's styles or the shared stylesheets, outside the phone rules
    (max-width up to 1000 px); superscripts, generated content, icons and drawn text (svg, canvas, maps) are exempt;
  - a page's table of forecast-model colours agrees with the figures' (scripts/lib/palette.py MODEL);
  - every page carries the site header and the site footer (apply_chrome's stamps), restyles neither (no bare
    ``footer`` rule) and sets its title in the one weight (an h1 rule's font-weight is 600; the homepage's hero is
    its own);
  - no label or text calls the zonal-mean zonal wind just a wind (LOOSE_WIND): pages, their sources and figure scripts.

    python scripts/site/style_check.py            # exit 1 with one line per finding
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import palette

REPO = Path(__file__).resolve().parents[2]
PAGES = (
    sorted(REPO.glob("*.html"))
    + sorted((REPO / "scripts/sst/pages").glob("*.html"))
    + sorted((REPO / "topics").glob("*.html"))
    + sorted((REPO / "guides").glob("*.html"))
    + sorted((REPO / "skewt").glob("*.html"))
)
SITE_CSS = REPO / "assets/site.css"
TOKENS = ("--bg", "--panel", "--surface", "--ink", "--ink2", "--muted", "--rule", "--edge", "--serif", "--sans")
ACCENTS = ("--accent", "--accent-hi", "--accent-light", "--accent-soft")
DARK_SET = ("--panel", "--ink", "--ink2", "--muted", "--muted-tint", "--rule", "--edge")
ROOT_SEL = re.compile(r"^(:root|html:root|html|body|html,\s*body)$")
STYLE = re.compile(r"<style[^>]*>(.*?)</style>", re.S)
RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
DECL = re.compile(r"(--[a-z0-9-]+)\s*:\s*([^;]+);")
HEX = re.compile(r"#([0-9a-fA-F]{6})\b")
FLOOR = {"px": 14.0, "rem": 0.875}
# a size written out, the low end of a clamp(), or the size inside the font shorthand
FONT_SIZE = re.compile(r"(?:font-size:\s*(?:clamp\(\s*)?|(?<![\w-])font:[^;{}]*?[\s/])(\d*\.?\d+)(px|rem)\b")
PHONE = re.compile(r"@media[^{]*max-width:\s*(\d+)px[^{]*\{")
DRAWN = re.compile(r"\bsu[bp]\b|katex|leaflet|::before|::after|svg|canvas|\.car\b|\.ico\b")  # marks and drawn text
SHARED_CSS = ("assets/site.css", "assets/stage.css", "assets/outlook.css")
# a model's key beside a colour: `aifs: "#..."`, or `'aifs', 'AIFS-ENS', '#...'`
MODEL_KEYS = "|".join(sorted(palette.MODEL, key=len, reverse=True))
MODEL_HEX = re.compile(
    rf"""(?<![\w.-])["']?({MODEL_KEYS})["']?\s*(?::|,\s*["'][^"'\n]{{0,24}}["']\s*,)\s*["'](#[0-9a-fA-F]{{6}})["']"""
)
H1_SIZE = re.compile(r"\bh1\b[^{}]*\{[^}]*font-size\s*:(?!\s*var\(--t-(h1|hero))[^;]+;")
FIRST_CSS = re.compile(
    r'<link\b(?![^>]*fonts\.googleapis)[^>]*rel="stylesheet"[^>]*>|<style\b'
)  # the font link is not a stylesheet of ours

# the surfaces each text token is read on: (text token, background token or literal, where)
PAIRS = [
    ("--muted", "--bg", "muted text on the page"),
    ("--muted", "--panel", "muted text on a card"),
    ("--muted-tint", "#e6edf4", "muted text on the viewers' control panel"),
    ("--ink2", "--bg", "card copy on the page"),
    ("--accent", "--bg", "links on the page"),
    ("--accent", "--panel", "links on a card"),
    ("--warm", "--panel", "a positive anomaly in text"),
    ("--cool", "--panel", "a negative anomaly in text"),
]


def luminance(hexv: str) -> float:
    def ch(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hexv[i : i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast(a: str, b: str) -> float:
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def site_tokens() -> dict[str, str]:
    """The html:root tokens of site.css, hex values only (var() references resolved one step)."""
    css = SITE_CSS.read_text()
    out: dict[str, str] = {}
    for sel, body in RULE.findall(css):
        if sel.strip().split("\n")[-1].strip() == "html:root":
            out.update(DECL.findall(body))
    for k, v in list(out.items()):
        m = re.fullmatch(r"var\((--[a-z0-9-]+)\)", v.strip())
        if m and m.group(1) in out:
            out[k] = out[m.group(1)]
    return {k: v.strip() for k, v in out.items()}


def small_type(rel: str, css: str) -> list[str]:
    """Literal font sizes under the floor, outside the phone rules."""
    phone = []
    for m in PHONE.finditer(css):
        if int(m.group(1)) > 1000:
            continue
        depth, i = 1, m.end()
        while i < len(css) and depth:
            depth += (css[i] == "{") - (css[i] == "}")
            i += 1
        phone.append((m.start(), i))
    out = []
    for m in FONT_SIZE.finditer(css):
        if float(m.group(1)) >= FLOOR[m.group(2)] or any(a <= m.start() < b for a, b in phone):
            continue
        rule = max(css.rfind("\n", 0, m.start()), css.rfind("}", 0, m.start())) + 1
        if not DRAWN.search(css[rule : m.start()]):
            out.append(f"{rel}: font-size {m.group(1)}{m.group(2)} is under the 14 px floor")
    return out


def model_colours(rel: str, html: str) -> list[str]:
    """A model's colour that is not the figures' (palette.MODEL)."""
    return [
        f"{rel}: {m.group(1)} is drawn {m.group(2)}, the site's colour for it is {palette.MODEL[m.group(1)]}"
        for m in MODEL_HEX.finditer(html)
        if m.group(2).lower() != palette.MODEL[m.group(1)]
    ]


OWN_FOOTER = {"skewt/index.html"}  # the explorer fills the window: its credits line is its footer
OWN_TITLE = {"index.html"}
H1_RULE = re.compile(r"(?:^|[};])\s*([^{};@]*\bh1)\s*\{([^}]*)\}")
WEIGHT = re.compile(r"font-weight:\s*([\w]+)|font:\s*(\d00)\s")


def chrome_findings(rel: str, html: str) -> list[str]:
    """The site header and footer, untouched, and the title's weight."""
    out = []
    if "<!-- sh:end -->" not in html:
        out.append(f"{rel}: no site header")
    if "<!-- sf:start -->" not in html and rel not in OWN_FOOTER:
        out.append(f"{rel}: no site footer")
    for block in STYLE.findall(html):
        if re.search(r"(?:^|[};])\s*footer\s*\{", block):
            out.append(f"{rel}: a bare footer rule restyles the site footer")
        if rel in OWN_TITLE:
            continue
        for selector, body in H1_RULE.findall(block):
            w = WEIGHT.search(body)
            if w and (w.group(1) or w.group(2)) != "600":
                out.append(
                    f"{rel}: {selector.strip()} sets the title's weight to {w.group(1) or w.group(2)}, the site's is 600"
                )
    return out


def page_findings(path: Path) -> list[str]:
    html = path.read_text()
    rel = path.relative_to(REPO).as_posix()
    if "/assets/site.css" not in html:
        return []  # a redirect stub or an embedded player: no chrome, its own styles
    out = model_colours(rel, html) + chrome_findings(rel, html)
    for block in STYLE.findall(html):
        out.extend(small_type(rel, block))
    head = html[: html.find("</head>")] if "</head>" in html else html
    m = FIRST_CSS.search(head)
    if m and "site.css" not in m.group(0):
        out.append(f"{rel}: the site stylesheet is not the head's first stylesheet (run scripts/site/apply_chrome.py)")
    for block in STYLE.findall(html):
        for sel, body in RULE.findall(block):
            selector = sel.strip().split("\n")[-1].strip()
            if not ROOT_SEL.match(selector):
                continue
            bg = re.search(r"--bg\s*:\s*(#[0-9a-fA-F]{6})", body)
            if bg and luminance(bg.group(1)) < 0.18:
                out.extend(dark_findings(rel, selector, bg.group(1), dict(DECL.findall(body))))
                continue  # a dark page's own theme
            if "dark" in sel or "theme" in sel:
                continue
            names = [n for n, _ in DECL.findall(body)]
            for n in names:
                if n in TOKENS:
                    out.append(f"{rel}: {selector} redefines the site token {n} (assets/site.css sets it)")
                elif n in ACCENTS and selector != "html:root":
                    out.append(f"{rel}: {selector} sets {n}; a theme accent goes on html:root")
        out.extend(
            f"{rel}: an inline h1 rule sets a literal size ({m.group(0).strip()[:60]}…); use var(--t-h1)"
            for m in H1_SIZE.finditer(block)
        )
    return out


def dark_findings(rel: str, selector: str, bg: str, decl: dict[str, str]) -> list[str]:
    """A dark theme block: the full colour set, and its text tokens readable on its own ground."""
    out = [
        f"{rel}: {selector} is a dark theme without {n} (site rules would read the light one)"
        for n in DARK_SET
        if n not in decl
    ]
    for n in ("--ink", "--ink2", "--muted"):
        v = decl.get(n, "").strip()
        if HEX.fullmatch(v) and contrast(v, bg) < 4.5:
            out.append(f"{rel}: {selector} {n} {v} on --bg {bg} is {contrast(v, bg):.2f}:1 (4.5 needed)")
    return out


def token_findings() -> list[str]:
    tok = site_tokens()
    out = []
    for text, back, where in PAIRS:
        fg = tok.get(text, text)
        bg = tok.get(back, back)
        if not (HEX.fullmatch(fg) and HEX.fullmatch(bg)):
            out.append(f"assets/site.css: cannot read {text} on {back} as hex ({fg!r} on {bg!r})")
            continue
        ratio = contrast(fg, bg)
        if ratio < 4.5:
            out.append(f"assets/site.css: {where}: {text} {fg} on {back} {bg} is {ratio:.2f}:1 (4.5 needed)")
    return out


BROWSER_MAP = re.compile(r"\bL\.map\(|class=\"mv-map\"")
FIGURE_MAP = re.compile(r"projection=\w*(?:ccrs|proj)\b", re.IGNORECASE)


def map_findings() -> list[str]:
    """Every map carries lines of latitude and longitude: assets/graticule.js in the browser, the house style in a
    figure (house.graticule, drawn when it is saved)."""
    out = []
    for p in (*PAGES, *(REPO / "assets").rglob("*.js"), REPO / "skewt/app.js"):
        text = p.read_text()
        if BROWSER_MAP.search(text) and "Graticule." not in text:
            out.append(f"{p.relative_to(REPO)}: a map without lines of latitude and longitude (assets/graticule.js)")
    ours = subprocess.run(["git", "ls-files", "scripts/*.py"], cwd=REPO, capture_output=True, text=True, check=True)
    for p in filter(Path.is_file, (REPO / f for f in ours.stdout.split())):
        text = p.read_text()
        if FIGURE_MAP.search(text) and "savefig(" in text and "house" not in text:
            out.append(f"{p.relative_to(REPO)}: maps drawn without the house style, which gives them their graticule")
    return out


# the vortex index by its name: a zonal mean of the zonal wind, never "the 10 hPa wind"
LOOSE_WIND = re.compile(
    r"zonal[- ]mean winds?\b(?! stress)"
    r"|(?<!zonal )\bwinds? (?:at|around) 60\s?(?:°|&deg;)"
    r"|\b10(?:&nbsp;|\s)hPa (?:vortex )?winds?\b",
    re.IGNORECASE,
)


def shown(text: str) -> list[tuple[int, str]]:
    """(line, string) of every string constant of a script but its docstrings."""
    tree = ast.parse(text)
    bodies = (n.body for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body)
    docs = {id(b[0].value) for b in bodies if isinstance(b[0], ast.Expr)}
    return [
        (n.lineno, n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    ]


def wording_findings() -> list[str]:
    """Labels and text that call the zonal-mean zonal wind just a wind: the pages, their sources and the figures."""
    out = []
    ours = subprocess.run(
        ["git", "ls-files", "*.html", "scripts/*.py"], cwd=REPO, capture_output=True, text=True, check=True
    )
    for rel in ours.stdout.split():
        p = REPO / rel
        if rel == "scripts/site/style_check.py" or "/research/" in rel or not p.is_file():
            continue
        text = p.read_text()
        if not LOOSE_WIND.search(text):
            continue
        for n, line in shown(text) if p.suffix == ".py" else enumerate(text.splitlines(), 1):
            if (m := LOOSE_WIND.search(line)) and not line.lstrip().startswith("//"):
                out.append(f"{rel}:{n}: '{m[0]}' is the zonal-mean zonal wind: say so")
    return out


def main() -> int:
    findings = token_findings() + map_findings() + wording_findings()
    for css in SHARED_CSS:
        findings += small_type(css, (REPO / css).read_text())
    for p in PAGES:
        findings += page_findings(p)
    for f in findings:
        print(f)
    print(f"style check: {len(PAGES)} pages, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
