"""Turn engine lines into the stable v1 JSON (docs/api-v1.md)."""
from . import layout
from .geometry import angle, angle_diff
from .text import language, script

STYLE = ("font_category", "font_name", "font_size_px", "bold", "italic", "slant_deg", "underline", "text_color",
         "background_color")


def arranged(lines):
    """Blocks of lines, both in reading order."""
    groups = layout.blocks([x.quad for x in lines], [script(x.text) == "Arab" for x in lines])
    return [[lines[i] for i in g] for g in groups]


def in_order(lines):
    return [x for b in arranged(lines) for x in b]


def text_of(blocks):
    return "\n\n".join("\n".join(x.text for x in b) for b in blocks)


def polygon(q):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in q]


def degrees(a):
    a = round(float(a), 2)
    return 180.0 if a == -180 else a + 0.0


def unknown_style():
    """Style estimation is not built yet, so every value is honestly unknown."""
    return {k: {"status": "unknown", "value": None, "confidence": 0.0} for k in STYLE}


def direction(text):
    return "rtl" if script(text) == "Arab" else "ltr"


def build(lines, shape, words=True, style=True):
    blocks = arranged(lines)
    out_lines, out_blocks = [], []
    page = layout.main_angle([x.quad for x in lines])
    for b, members in enumerate(blocks, 1):
        lang = language("\n".join(x.text for x in members))
        ids = []
        for x in members:
            n = f"l{len(out_lines) + 1}"
            ids.append(n)
            a, own = degrees(angle(x.quad)), language(x.text)
            s = script(x.text)
            out_lines.append({
                "id": n, "block": f"b{b}", "text": x.text, "confidence": round(x.confidence, 4),
                # A short line gives no hint of its own; its paragraph often does.
                "language": own if own != "und" or s != script("\n".join(y.text for y in members)) else lang,
                "script": s, "direction": direction(x.text), "polygon": polygon(x.quad), "angle": a,
                "merged_from": x.merged_from, "style": unknown_style() if style else None,
                "words": [{
                    "id": f"{n}w{i}", "text": w.text, "confidence": round(w.confidence, 4), "language": language(w.text),
                    "script": script(w.text), "polygon": polygon(w.quad), "polygon_source": w.source, "angle": a,
                    "style": None} for i, w in enumerate(x.words, 1)] if words else []})
        text = "\n".join(x.text for x in members)
        q = layout.hull_quad([x.quad for x in members])
        out_blocks.append({"id": f"b{b}", "text": text, "lines": ids, "language": lang, "direction": direction(text),
                           "polygon": polygon(q), "angle": degrees(angle(q))})
    return {"image": {"width": shape[1], "height": shape[0],
                      "angle": None if page is None else degrees(angle_diff(page, 0))},
            "text": text_of(blocks), "blocks": out_blocks, "lines": out_lines}
