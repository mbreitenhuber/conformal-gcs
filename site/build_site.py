#!/usr/bin/env python
"""Build the static results site from site/examples.yaml.

Usage: python site/build_site.py [--yaml PATH] [--out DIR] [--force] [--prune] [--allow-id-change]

Never runs git, never writes outside --out and site/.cache/.
Exit code: 0 = built, 1 = validation / id / size error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

SITE_DIR = Path(__file__).resolve().parent
REPO = SITE_DIR.parent
CACHE_PATH = SITE_DIR / ".cache" / "manifest.json"
MB = 1024 * 1024
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
PAGES = ("open_loop", "closed_loop")
WARN_FILE, MAX_FILE, WARN_TOTAL, MAX_TOTAL = 20 * MB, 50 * MB, 800 * MB, 1024 * MB


SITE_KEYS = {"title", "summary", "citation", "base_url", "fonts"}
CAT_KEYS = {"title", "intro", "examples"}
# 004: the examples show time sliders (self-contained HTML), no videos and no thumbnails
EX_KEYS = {"id", "title", "slider", "slider_caption", "slider2", "slider2_caption", "view3d",
           "description", "params", "legend", "filmstrip",  # filmstrip: PNG the thumbnail is cut from (005)
           "group", "group_intro",  # group/group_intro: optional section heading over this and later examples (003)
           "group_collapsed",  # true: the menu and the landing page show one link to the group, not its examples
           "nav_title",  # optional shorter title for the menu and the landing page (the section keeps "title")
           "center_details",  # true: table and legend centred under the slider
           "layout"}  # stacked (default); row: slider | [3D view over table] (one slider, needs a 3D view);
                      # pair: the two sliders side by side (needs slider2); side: slider | table (one slider, no 3D view)
EX_REQUIRED = {"id", "title", "slider", "description"}
# Design-choices page: sections of 1-4 3D views, no video, no thumbnail
DESIGN = "design_choices"
DESIGN_KEYS = {"title", "intro", "sections"}
SECTION_KEYS = {"id", "title", "views", "description", "params", "thumb",  # thumb: landing-page image (005)
                "nav_title"}  # optional shorter title for the menu and the landing page
SECTION_REQUIRED = {"id", "title", "views", "description"}
VIEW_KEYS = {"file", "caption"}
MAX_VIEWS = 4


class BuildError(Exception):
    pass


# ---------------------------------------------------------------- validation
def _keys(d, allowed, required, where):
    """Check that d is a mapping with only allowed keys and all required keys."""
    if not isinstance(d, dict):
        raise BuildError(f"{where}: must be a mapping")
    for k in d:
        if k not in allowed:
            raise BuildError(f"{where}: unknown key '{k}' (allowed: {sorted(allowed)})")
    for k in required:
        if k not in d:
            raise BuildError(f"{where}: missing required key '{k}'")


def _src(rel, exts, where):
    """Resolve a repo-relative source path; reject escapes, wrong suffix, missing/empty/huge files."""
    if not isinstance(rel, str):
        raise BuildError(f"{where}: path must be a string")
    p = (REPO / rel).resolve()
    if not p.is_relative_to(REPO.resolve()):
        raise BuildError(f"{where}: '{rel}' is outside the repository")
    if p.suffix.lower() not in exts:
        raise BuildError(f"{where}: '{rel}' must have extension {exts}")
    if not p.is_file():
        raise BuildError(f"{where}: file not found: {rel}")
    size = p.stat().st_size
    if size == 0:
        raise BuildError(f"{where}: file is empty: {rel}")
    if size > MAX_FILE:
        raise BuildError(f"{where}: source > 50 MB: {rel}")
    return p


def load_and_validate(yaml_path: Path) -> dict:
    """Parse examples.yaml and validate every field (no file is written here)."""
    if not yaml_path.is_file():
        raise BuildError(f"yaml file not found: {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    _keys(cfg, {"site", *PAGES, DESIGN}, {"site", *PAGES}, "top level")
    site = cfg["site"]
    _keys(site, SITE_KEYS, {"title", "summary", "base_url"}, "site")
    site.setdefault("citation", "")
    site.setdefault("fonts", "system")
    if site["fonts"] not in ("system", "portfolio"):
        raise BuildError("site.fonts must be 'system' or 'portfolio'")
    for k in ("title", "summary", "base_url"):
        if not isinstance(site[k], str):
            raise BuildError(f"site.{k} must be a string")
    if not site["base_url"].endswith("/"):
        site["base_url"] += "/"
    seen = set()
    for page in PAGES:
        cat = cfg[page]
        _keys(cat, CAT_KEYS, CAT_KEYS, page)
        if not isinstance(cat["examples"], list) or not cat["examples"]:
            raise BuildError(f"{page}.examples must be a non-empty list")
        for i, ex in enumerate(cat["examples"]):
            where = f"{page}[{i}]"
            _keys(ex, EX_KEYS, EX_REQUIRED, where)
            eid = ex["id"]
            where = f"{page}:{eid}"
            if not isinstance(eid, str) or not ID_RE.match(eid):
                raise BuildError(f"{where}: id must match {ID_RE.pattern}")
            if eid in seen:
                raise BuildError(f"{where}: duplicate id")
            seen.add(eid)
            ex["_slider"] = _src(ex["slider"], {".html"}, where + ".slider")
            ex["_slider2"] = _src(ex["slider2"], {".html"}, where + ".slider2") if "slider2" in ex else None
            ex["_view3d"] = _src(ex["view3d"], {".html"}, where + ".view3d") if "view3d" in ex else None
            ex["_filmstrip"] = _src(ex["filmstrip"], {".png"}, where + ".filmstrip") if "filmstrip" in ex else None
            for k in ("slider_caption", "slider2_caption"):
                if not isinstance(ex.setdefault(k, ""), str):
                    raise BuildError(f"{where}.{k} must be a string")
            if ex["slider2_caption"] and not ex["_slider2"]:
                raise BuildError(f"{where}: slider2_caption needs a slider2")
            for k in ("group", "group_intro"):
                if not isinstance(ex.setdefault(k, ""), str):
                    raise BuildError(f"{where}.{k} must be a string")
            if ex["group_intro"] and not ex["group"]:
                raise BuildError(f"{where}: group_intro needs a group")
            ex["_group_id"] = re.sub(r"[^a-z0-9]+", "-", ex["group"].lower()).strip("-")
            if ex["group"] and not ex["_group_id"]:
                raise BuildError(f"{where}: group {ex['group']!r} gives an empty anchor")
            if not isinstance(ex.setdefault("group_collapsed", False), bool):
                raise BuildError(f"{where}.group_collapsed must be true or false")
            if ex["group_collapsed"] and not ex["group"]:
                raise BuildError(f"{where}: group_collapsed needs a group")
            ex["_nav"] = _nav_title(ex, where)
            if not isinstance(ex.setdefault("center_details", False), bool):
                raise BuildError(f"{where}.center_details must be true or false")
            if ex.setdefault("layout", "stacked") not in ("stacked", "row", "pair", "side"):
                raise BuildError(f"{where}.layout must be stacked, row, pair or side")
            if ex["layout"] == "row" and (not ex["_view3d"] or ex["_slider2"]):
                raise BuildError(f"{where}: layout row needs a view3d and only one slider")
            if ex["layout"] == "pair" and (not ex["_slider2"] or ex["_view3d"]):
                raise BuildError(f"{where}: layout pair needs slider2 and no view3d")
            if ex["layout"] == "side" and (ex["_slider2"] or ex["_view3d"]):
                raise BuildError(f"{where}: layout side needs one slider and no view3d")
            for k in ("title", "description"):
                if not isinstance(ex[k], str):
                    raise BuildError(f"{where}.{k} must be a string")
            ex["params"] = ex.get("params") or []
            ex["legend"] = ex.get("legend") or []
            if not isinstance(ex["params"], list) or not isinstance(ex["legend"], list):
                raise BuildError(f"{where}: params and legend must be lists")
            for p in ex["params"]:
                _keys(p, {"label", "value"}, {"label", "value"}, where + ".params")
            ex["legend"] = ex.get("legend") or []
            for lg in ex["legend"]:
                # one colour, or a gradient (a list of >= 2 colours, e.g. a tube coloured by time)
                _keys(lg, {"color", "gradient", "label"}, {"label"}, where + ".legend")
                if ("color" in lg) == ("gradient" in lg):
                    raise BuildError(f"{where}.legend: {lg['label']!r} needs exactly one of color and gradient")
                cols = [lg["color"]] if "color" in lg else lg["gradient"]
                if not isinstance(cols, list) or len(cols) < 1 + ("gradient" in lg):
                    raise BuildError(f"{where}.legend: the gradient of {lg['label']!r} needs at least 2 colours")
                for c in cols:
                    if not COLOR_RE.match(str(c)):
                        raise BuildError(f"{where}.legend: bad colour {c!r} (need #RRGGBB)")
            ex["paragraphs"] = [p.strip() for p in re.split(r"\n\s*\n", ex["description"]) if p.strip()]
    if DESIGN in cfg:
        _validate_design(cfg[DESIGN], seen)
    return cfg


def _nav_title(item, where: str) -> str:
    """The label in the menu and on the landing page: `nav_title` if given, else `title`."""
    t = item.get("nav_title", item["title"])
    if not isinstance(t, str) or not t.strip():
        raise BuildError(f"{where}.nav_title must be a non-empty string")
    return t


def nav_items(examples) -> list:
    """Menu of a category page: dicts with kind 'group' (an unlinked group label) or 'link' (anchor, label, and the
    example whose thumbnail the landing page shows). A group with `group_collapsed` is one link to its heading."""
    items, collapsed = [], False
    for ex in examples:
        if ex["group"]:
            collapsed = ex["group_collapsed"]
            if collapsed:
                items.append({"kind": "link", "anchor": ex["_group_id"], "label": ex["group"], "ex": ex})
                continue
            items.append({"kind": "group", "label": ex["group"]})
        elif collapsed:
            continue
        items.append({"kind": "link", "anchor": ex["id"], "label": ex["_nav"], "ex": ex})
    return items


def _validate_design(des, seen: set) -> None:
    """The design-choices block: sections with 1-4 3D views each (ids share `seen` with the examples)."""
    _keys(des, DESIGN_KEYS, DESIGN_KEYS, DESIGN)
    for k in ("title", "intro"):
        if not isinstance(des[k], str):
            raise BuildError(f"{DESIGN}.{k} must be a string")
    if not isinstance(des["sections"], list) or not des["sections"]:
        raise BuildError(f"{DESIGN}.sections must be a non-empty list")
    for i, sec in enumerate(des["sections"]):
        _keys(sec, SECTION_KEYS, SECTION_REQUIRED, f"{DESIGN}[{i}]")
        sid = sec["id"]
        where = f"{DESIGN}:{sid}"
        if not isinstance(sid, str) or not ID_RE.match(sid):
            raise BuildError(f"{where}: id must match {ID_RE.pattern}")
        if sid in seen:
            raise BuildError(f"{where}: duplicate id")
        seen.add(sid)
        for k in ("title", "description"):
            if not isinstance(sec[k], str):
                raise BuildError(f"{where}.{k} must be a string")
        views = sec["views"]
        if not isinstance(views, list) or not 1 <= len(views) <= MAX_VIEWS:
            raise BuildError(f"{where}.views must be a list of 1-{MAX_VIEWS} entries")
        for n, v in enumerate(views):
            _keys(v, VIEW_KEYS, VIEW_KEYS, f"{where}.views[{n}]")
            if not isinstance(v["caption"], str):
                raise BuildError(f"{where}.views[{n}].caption must be a string")
            v["_src"] = _src(v["file"], {".html"}, f"{where}.views[{n}].file")
        sec["_nav"] = _nav_title(sec, where)
        sec["_thumb"] = _src(sec["thumb"], {".png", ".jpg"}, where + ".thumb") if "thumb" in sec else None
        sec["params"] = sec.get("params") or []
        if not isinstance(sec["params"], list):
            raise BuildError(f"{where}: params must be a list")
        for p in sec["params"]:
            _keys(p, {"label", "value"}, {"label", "value"}, where + ".params")
        sec["paragraphs"] = [p.strip() for p in re.split(r"\n\s*\n", sec["description"]) if p.strip()]


def _sections(cfg) -> list:
    return cfg[DESIGN]["sections"] if DESIGN in cfg else []


def _all_ids(cfg) -> dict:
    """{id: page} over the category pages and the design-choices page."""
    ids = {ex["id"]: p for p in PAGES for ex in cfg[p]["examples"]}
    ids.update({sec["id"]: DESIGN for sec in _sections(cfg)})
    return ids


def check_ids(cfg, out: Path, allow: bool):
    """Refuse builds that drop or move an id recorded in ids.json (published deep links)."""
    prev_path = out / "ids.json"
    if not prev_path.exists():
        return
    try:
        prev = json.loads(prev_path.read_text())
    except json.JSONDecodeError as e:
        raise BuildError(f"{prev_path} is corrupt: {e}")
    now = _all_ids(cfg)
    bad = [f"{i} ({pg})" for i, pg in prev.items() if now.get(i) != pg]
    if bad and not allow:
        raise BuildError("published ids vanished or moved page (deep links would break): "
                         + ", ".join(bad) + ". Use --allow-id-change to override.")


# ---------------------------------------------------------------- files
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Layout of render_filmstrip (conformal_gcs/visualization/scene_viz.py); must match it (005).
FS_DPI, FS_COL_IN, FS_ROW_IN, FS_BOTTOM_IN, FS_TOP_IN = 140, 3.3, 4.0, 2.2, 1.0
THUMB_W = 480


def _trim_and_scale(img, dest: Path):
    """Trim the white border, scale to THUMB_W wide and save as PNG (atomic)."""
    import numpy as np
    from PIL import Image

    ys, xs = np.nonzero((np.asarray(img).astype(int) < 245).any(axis=2))
    if not len(xs):
        raise BuildError(f"{dest.name}: the image is empty")
    img = img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    img = img.resize((THUMB_W, max(round(img.height * THUMB_W / img.width), 1)), Image.LANCZOS)
    tmp = dest.with_name(dest.name + ".tmp")
    img.save(tmp, format="PNG", optimize=True)
    tmp.replace(dest)


def image_thumb(src: Path, dest: Path):
    """Landing-page thumbnail of a design-choices section: the given image, trimmed and scaled (005)."""
    from PIL import Image

    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    _trim_and_scale(im.convert("RGB"), dest)


def filmstrip_panel(src: Path, dest: Path, row: str):
    """Cut the last-column panel of row `row` ("first"/"last") out of a filmstrip PNG (005): rebuild the figure's
    gridspec from the PNG size, crop that cell with a 3 px margin, trim the white border, scale to THUMB_W wide."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    im = Image.open(src).convert("RGB")
    W, H = im.size
    fig_w, fig_h = W / FS_DPI, H / FS_DPI
    n, rows = round(fig_w / FS_COL_IN), round((fig_h - FS_BOTTOM_IN) / FS_ROW_IN)
    if n < 1 or rows < 1 or abs(fig_w - n * FS_COL_IN) > 0.02 or abs(fig_h - rows * FS_ROW_IN - FS_BOTTOM_IN) > 0.02:
        raise BuildError(f"{src}: {W}x{H} px does not fit the filmstrip layout of render_filmstrip (see 005)")
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(rows, n, left=0.02, right=0.98, top=1 - FS_TOP_IN / fig_h, bottom=FS_BOTTOM_IN / fig_h,
                          wspace=0.08, hspace=0.42)
    b = gs[rows - 1 if row == "last" else 0, n - 1].get_position(fig)
    plt.close(fig)
    m = 3
    cell = im.crop((max(int(b.x0 * W) - m, 0), max(int((1 - b.y1) * H) - m, 0),
                    min(int(b.x1 * W) + m, W), min(int((1 - b.y0) * H) + m, H)))
    _trim_and_scale(cell, dest)


# ---------------------------------------------------------------- cache
class Cache:
    def __init__(self, force):
        self.force = force
        try:
            self.d = json.loads(CACHE_PATH.read_text())
        except Exception:
            self.d = {}

    def fresh(self, rel, src_hash, settings, dest: Path):
        e = self.d.get(rel)
        return (not self.force and e and e["src_sha256"] == src_hash and e["settings"] == settings
                and dest.exists() and sha256(dest) == e["out_sha256"])

    def record(self, rel, src_hash, settings, dest: Path):
        self.d[rel] = {"src_sha256": src_hash, "settings": settings, "out_sha256": sha256(dest)}

    def save(self):
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(self.d, indent=2, sort_keys=True))


# ---------------------------------------------------------------- build
def process_media(cfg, out: Path, cache: Cache):
    """Copy every slider and 3D view byte for byte to assets/<id>/ (004: no videos, no thumbnails)."""
    for page in PAGES:
        for ex in cfg[page]["examples"]:
            eid = ex["id"]
            adir = out / "assets" / eid
            adir.mkdir(parents=True, exist_ok=True)
            ex["_state"] = {}
            for kind in ("slider", "slider2", "view3d"):
                src = ex["_" + kind]
                if src is None:
                    continue
                dest = adir / f"{kind}.html"
                rel = dest.relative_to(out).as_posix()
                h = sha256(src)
                if cache.fresh(rel, h, "copy", dest):
                    ex["_state"][kind] = "cached"
                else:
                    if src.stat().st_size > MAX_FILE:
                        raise BuildError(f"{src} is larger than 50 MB")
                    shutil.copyfile(src, dest)
                    cache.record(rel, h, "copy", dest)
                    ex["_state"][kind] = "copied"
                ex.setdefault("_hash", {})[kind] = sha256(dest)[:8]
            keep = {f"{k}.html" for k in ex["_state"]}
            if ex["_filmstrip"]:  # 005: closed loop -> the closed-loop (last) row, open loop -> the first robot
                row = "last" if page == "closed_loop" else "first"
                dest, settings = adir / "thumb.png", f"thumb|{row}|{THUMB_W}"
                h = sha256(ex["_filmstrip"])
                if cache.fresh(dest.relative_to(out).as_posix(), h, settings, dest):
                    ex["_state"]["thumb"] = "cached"
                else:
                    filmstrip_panel(ex["_filmstrip"], dest, row)
                    cache.record(dest.relative_to(out).as_posix(), h, settings, dest)
                    ex["_state"]["thumb"] = "cut"
                ex.setdefault("_hash", {})["thumb"] = sha256(dest)[:8]
                keep.add("thumb.png")
            for f in adir.iterdir():  # files of earlier builds (video.mp4, thumb.jpg, a dropped slider2.html)
                if f.is_file() and f.name not in keep:
                    f.unlink()
                    print(f"  removed old assets/{eid}/{f.name}")
    for sec in _sections(cfg):  # 3D views are copied byte for byte, like `view3d`
        adir = out / "assets" / sec["id"]
        adir.mkdir(parents=True, exist_ok=True)
        sec["_state"] = []
        for n, v in enumerate(sec["views"], start=1):
            dest = adir / f"view{n}.html"
            rel = dest.relative_to(out).as_posix()
            h = sha256(v["_src"])
            if cache.fresh(rel, h, "copy", dest):
                sec["_state"].append("cached")
            else:
                shutil.copyfile(v["_src"], dest)
                cache.record(rel, h, "copy", dest)
                sec["_state"].append("copied")
            v["_name"] = dest.name
            v["_hash"] = sha256(dest)[:8]
        sec["_thumb_hash"] = None
        if sec["_thumb"]:
            dest, settings = adir / "thumb.png", f"image|{THUMB_W}"
            rel, h = dest.relative_to(out).as_posix(), sha256(sec["_thumb"])
            if not cache.fresh(rel, h, settings, dest):
                image_thumb(sec["_thumb"], dest)
                cache.record(rel, h, settings, dest)
            sec["_thumb_hash"] = sha256(dest)[:8]
        elif (adir / "thumb.png").exists():
            (adir / "thumb.png").unlink()


def _landing_groups(cfg) -> list:
    """Landing page: one section per page (open loop, closed loop, design choices), each a list of cards
    (anchor, label, id of the thumbnail's asset folder, thumbnail hash or None), the same entries as the menu."""
    groups = [(p, cfg[p]["title"], [(it["anchor"], it["label"], it["ex"]["id"],
                                     it["ex"]["_hash"].get("thumb") if it["ex"]["_filmstrip"] else None)
                                    for it in nav_items(cfg[p]["examples"]) if it["kind"] == "link"]) for p in PAGES]
    if DESIGN in cfg:
        groups.append((DESIGN, cfg[DESIGN]["title"], [(sec["id"], sec["_nav"], sec["id"], sec["_thumb_hash"])
                                                      for sec in _sections(cfg)]))
    return groups


def render(cfg, out: Path):
    env = Environment(loader=FileSystemLoader(SITE_DIR / "templates"), autoescape=True,
                      undefined=StrictUndefined)
    site = cfg["site"]
    css = (SITE_DIR / "static" / "style.css").read_text(encoding="utf-8")
    if site["fonts"] == "system":
        css = re.sub(r"/\* FONTS-BEGIN \*/.*?/\* FONTS-END \*/\n?", "", css, flags=re.S)
    assets = out / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "style.css").write_text(css, encoding="utf-8")
    shutil.copyfile(SITE_DIR / "static" / "nav.js", assets / "nav.js")
    if site["fonts"] == "portfolio":
        (assets / "fonts").mkdir(exist_ok=True)
        for f in (SITE_DIR / "static" / "fonts").glob("*.ttf"):
            shutil.copyfile(f, assets / "fonts" / f.name)
    v = {"css": sha256(assets / "style.css")[:8], "js": sha256(assets / "nav.js")[:8]}
    ctx = {"site": site, "v": v, "pages": {p: cfg[p] for p in PAGES}, "has_design": DESIGN in cfg}
    (out / "index.html").write_text(env.get_template("landing.html.j2").render(
        page="index", groups=_landing_groups(cfg), **ctx), encoding="utf-8")
    for p in PAGES:
        (out / f"{p}.html").write_text(env.get_template("category.html.j2").render(
            page=p, cat=cfg[p], nav=nav_items(cfg[p]["examples"]), has_groups=any(ex["group"] for ex in cfg[p]["examples"]), **ctx),
            encoding="utf-8")
    if DESIGN in cfg:
        (out / f"{DESIGN}.html").write_text(env.get_template("design.html.j2").render(
            page=DESIGN, des=cfg[DESIGN], **ctx), encoding="utf-8")
    ids = _all_ids(cfg)
    (out / "ids.json").write_text(json.dumps(ids, indent=2, sort_keys=True) + "\n")
    (out / ".nojekyll").touch()
    return ids


def report(cfg, out: Path, ids, prune: bool):
    print()
    for p in PAGES:
        for ex in cfg[p]["examples"]:
            a = out / "assets" / ex["id"]
            s = ex["_state"]
            files = {"slider": "slider.html", "slider2": "slider2.html", "view3d": "view3d.html", "thumb": "thumb.png"}
            names = {"slider": "slider", "slider2": "slider2", "view3d": "3D", "thumb": "thumb"}
            line = f"{ex['id']}: " + ", ".join(
                f"{names[k]} {(a / files[k]).stat().st_size / MB:.2f} MB ({st})" for k, st in s.items())
            print(line)
            print(f"    {cfg['site']['base_url']}{p}.html#{ex['id']}")
    for sec in _sections(cfg):
        a = out / "assets" / sec["id"]
        mb = sum((a / v["_name"]).stat().st_size for v in sec["views"]) / MB
        print(f"{sec['id']}: {len(sec['views'])} 3D view(s), {mb:.2f} MB ({', '.join(sec['_state'])})")
        print(f"    {cfg['site']['base_url']}{DESIGN}.html#{sec['id']}")
    stale = [d.name for d in (out / "assets").iterdir() if d.is_dir() and d.name not in ids and d.name != "fonts"]
    for name in stale:
        if prune:
            shutil.rmtree(out / "assets" / name)
            print(f"pruned stale assets/{name}")
        else:
            print(f"stale assets folder (use --prune to delete): assets/{name}")
    total, err = 0, []
    for f in out.rglob("*"):
        if ".git" in f.relative_to(out).parts or not f.is_file():
            continue
        sz = f.stat().st_size
        total += sz
        if sz > MAX_FILE:
            err.append(f"{f} is {sz / MB:.1f} MB (> 50 MB)")
        elif sz > WARN_FILE:
            print(f"WARNING: {f.relative_to(out)} is {sz / MB:.1f} MB (> 20 MB)")
    print(f"\nTotal site size: {total / MB:.2f} MB")
    if total > WARN_TOTAL:
        print("WARNING: site above 800 MB")
    if total > MAX_TOTAL:
        err.append("site exceeds 1 GB")
    if err:
        raise BuildError("; ".join(err))


def main():
    """CLI entry: validate, process media, render, report. Exit 1 on any validation/build error."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default=str(SITE_DIR / "examples.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--allow-id-change", action="store_true")
    a = ap.parse_args()
    try:
        if a.out is None:
            out = (REPO.parent / "conformal-gcs-site").resolve()
            if not (out / ".git").exists():
                raise BuildError(
                    f"{out} is not a git worktree. Set it up first:\n"
                    "  git worktree add --orphan -b gh-pages ../conformal-gcs-site\n"
                    "  (then add an empty .nojekyll and commit it)")
        else:
            out = Path(a.out).resolve()
        cfg = load_and_validate(Path(a.yaml))
        out.mkdir(parents=True, exist_ok=True)  # only after validation succeeded
        check_ids(cfg, out, a.allow_id_change)
        cache = Cache(a.force)
        process_media(cfg, out, cache)
        ids = render(cfg, out)
        cache.save()
        report(cfg, out, ids, a.prune)
    except BuildError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (yaml.YAMLError, OSError) as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
