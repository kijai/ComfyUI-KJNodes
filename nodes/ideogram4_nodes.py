"""Ideogram 4 prompt builder.

A single self-contained node with a visual bbox editor: draw regions on a blank
canvas, set each region's type/desc/text/color palette, and assemble the Ideogram 4 JSON caption prompt.
"""

import json
import os
import re
import logging

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

from comfy_api.latest import io


_FONT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fonts", "FreeMono.ttf")


def _hex_rgb(h):
    h = h.lstrip("#") if isinstance(h, str) else ""
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):                # color names ("orange") etc. -> white
        return (255, 255, 255)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _readable(rgb):
    # Lighten toward white if too dark, so box-colored text stays legible on the dark canvas.
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum < 130:
        t = (130 - lum) / (255 - lum)
        r, g, b = round(r + (255 - r) * t), round(g + (255 - g) * t), round(b + (255 - b) * t)
    return (r, g, b)


def _font(size):
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except Exception:
        try:
            return ImageFont.load_default(size)
        except Exception:
            return ImageFont.load_default()


def _wrap(draw, text, font, max_w):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            test = word if not line else line + " " + word
            if line and draw.textlength(test, font=font) > max_w:
                lines.append(line)
                line = word
            else:
                line = test
        lines.append(line)
    return lines


def _render_preview(boxes, width, height, bg=None, brightness=50, refs=None):
    # Render the regions + prompts over the reference image (or a black canvas).
    # refs: optional (IMAGE, MASK) at canvas size, pasted un-dimmed where the mask is set (per-box reference images).
    if bg is not None:
        iw, ih = bg.size
        long_edge = max(iw, ih)
        scale = min(1.0, 1024 / long_edge) if long_edge > 0 else 1.0
        rw, rh = max(1, round(iw * scale)), max(1, round(ih * scale))
        base = bg.convert("RGB").resize((rw, rh), Image.LANCZOS)
        if brightness < 100:                                # dim to match the editor's brightness slider
            base = ImageEnhance.Brightness(base).enhance(max(0.0, brightness / 100.0))
        img = base.convert("RGBA")
    else:
        long_edge = max(width, height)
        scale = min(1.0, 1024 / long_edge) if long_edge > 0 else 1.0
        rw = max(1, round(width * scale))
        rh = max(1, round(height * scale))
        img = Image.new("RGBA", (rw, rh), (0, 0, 0, 255))    # black so the overlay composites cleanly
    if refs is not None:
        rimg = Image.fromarray((refs[0][0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)).resize((rw, rh), Image.LANCZOS)
        rmask = Image.fromarray((refs[1][0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8), "L").resize((rw, rh), Image.BILINEAR)
        img = Image.composite(rimg.convert("RGBA"), img, rmask)
    overlay = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    fs = max(10, round(rh / 64))
    font = _font(fs)
    tag_font = _font(max(9, fs - 2))
    lh = fs + 2

    for i, box in enumerate(boxes):
        if not isinstance(box, dict) or box.get("nobbox"):
            continue                                        # skip unplaced elements (no real location)
        palette = [c for c in (box.get("palette") or []) if c]
        r, g, b = _hex_rgb(palette[0]) if palette else (140, 140, 140)   # box = first palette color, else grey
        x1 = max(0, min(rw, round(box.get("x", 0) * rw)))
        y1 = max(0, min(rh, round(box.get("y", 0) * rh)))
        x2 = max(0, min(rw, round((box.get("x", 0) + box.get("w", 0)) * rw)))
        y2 = max(0, min(rh, round((box.get("y", 0) + box.get("h", 0)) * rh)))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        draw.rectangle([x1, y1, x2, y2], outline=(r, g, b, 255), width=2)

        pal5 = palette[:5]                                   # palette shown as a strip along the top edge
        if pal5 and (x2 - x1) > 2:
            sh = max(5, fs // 2)
            seg = (x2 - x1) / len(pal5)
            for p, hexc in enumerate(pal5):
                sx = x1 + round(p * seg)
                draw.rectangle([sx, y1, x1 + round((p + 1) * seg), y1 + sh], fill=_hex_rgb(hexc))

        etype = "text" if box.get("type") == "text" else "obj"
        tag = str(i + 1).zfill(2)
        tw = draw.textlength(tag, font=tag_font)
        draw.rectangle([x1, y1, x1 + tw + 6, y1 + fs + 2], fill=(r, g, b, 255))  # tag chip = box color
        tagfill = (0, 0, 0, 255) if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else (255, 255, 255, 255)
        draw.text((x1 + 3, y1 + 1), tag, fill=tagfill, font=tag_font)

        body = box.get("desc", "") or ""
        if etype == "text" and box.get("text"):
            body = '"%s"%s' % (box["text"], " — " + body if body else "")
        if body and (x2 - x1) > 8:
            ty = y1 + fs + 5
            for line in _wrap(draw, body, font, x2 - x1 - 8):
                if ty > y2:
                    break
                draw.text((x1 + 4, ty), line, fill=_readable((r, g, b)) + (255,), font=font)
                ty += lh

    img = Image.alpha_composite(img, overlay).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _norm_bbox(box, sx=1000, sy=1000, order="yx"):
    # {x, y, w, h} fractions (0-1) -> bbox; x scaled by sx, y by sy.
    # Default sx=sy=1000 is the Ideogram-standard 0-1000 grid; pass (width, height) for absolute pixels.
    # order="yx" -> [ymin, xmin, ymax, xmax] (Ideogram); "xy" -> [xmin, ymin, xmax, ymax] (Qwen/standard).
    def cx(v):
        return max(0, min(sx, round(v * sx)))
    def cy(v):
        return max(0, min(sy, round(v * sy)))
    x, y, w, h = box.get("x", 0.0), box.get("y", 0.0), box.get("w", 0.0), box.get("h", 0.0)
    ymin, xmin, ymax, xmax = cy(y), cx(x), cy(y + h), cx(x + w)
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    return [xmin, ymin, xmax, ymax] if order == "xy" else [ymin, xmin, ymax, xmax]


def _palette(colors):
    # ["#rrggbb", ...] (or autogrow dict) -> ["#RRGGBB", ...] in order, dropping empties.
    if isinstance(colors, dict):
        colors = colors.values()
    return [c.upper() for c in colors if c]


def _dumps(v, lvl=0, ind="    "):
    # Like json.dumps(ensure_ascii=False, indent=ind), but scalar arrays stay on one line.
    pad, end = ind * (lvl + 1), ind * lvl
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        if not v:
            return "[]"
        if all(not isinstance(x, (dict, list)) for x in v):
            return "[" + ", ".join(_dumps(x, lvl, ind) for x in v) + "]"
        return "[\n" + ",\n".join(pad + _dumps(x, lvl + 1, ind) for x in v) + "\n" + end + "]"
    if isinstance(v, dict):
        if not v:
            return "{}"
        items = [pad + json.dumps(k, ensure_ascii=False) + ": " + _dumps(val, lvl + 1, ind) for k, val in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + end + "}"
    return json.dumps(v, ensure_ascii=False)


def _parse_json_list(s):
    if s:
        try:
            v = json.loads(s)
            if isinstance(v, list):
                return v
        except json.JSONDecodeError:
            pass
    return []


def _repair_json(s):
    # Slice out the outermost {...} (drops ``` fences / prose), then strip trailing commas before
    # } or ] — the leading "(...)" alt matches whole strings first, so quoted commas are untouched.
    t = s.strip()
    if t.startswith('"'):                                   # bare "key": ... list (outer braces lost in a copy)
        bare = re.sub(r'"(?:[^"\\]|\\.)*"', "", t)
        t = "{" + t + ("}" if bare.count("{") >= bare.count("}") else "")
    i, j = t.find("{"), t.rfind("}")
    t = t[i:j + 1] if (i != -1 and j > i) else t
    return re.sub(r'("(?:[^"\\]|\\.)*")|,(\s*[}\]])', lambda m: m.group(1) or m.group(2), t)


def _loads_caption(s, tag="Ideogram4PromptBuilderKJ"):
    # Parse a caption dict; on failure retry once with the lenient repair. Returns dict or None.
    for cand in ((s, _repair_json(s)) if s and s.strip() else ()):
        try:
            v = json.loads(cand)
            if isinstance(v, dict):
                if cand is not s:
                    logging.warning(f"[{tag}] import_json had errors; recovered with lenient parse")
                return v
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _seed_boxes(bboxes, width, height, blank):
    # BoundingBox input (pixel {x, y, width, height}) -> editor boxes carrying the model's blank fields.
    if isinstance(bboxes, dict):                             # a single BoundingBox is a bare {x,y,width,height} dict
        frame = [bboxes]
    elif bboxes and isinstance(bboxes[0], (list, tuple)):
        frame = bboxes[0]                                    # per-frame nesting: [[box, ...], ...]
    else:
        frame = bboxes or []                                 # flat list of boxes
    return [{"x": bb.get("x", 0) / width, "y": bb.get("y", 0) / height,
             "w": bb.get("width", 0) / width, "h": bb.get("height", 0) / height, **blank}
            for bb in frame if isinstance(bb, dict)]


def _bbox_outputs(boxes, width, height):
    # Pixel-space bboxes ({x, y, width, height}) for SAM3 / BoundingBox consumers, in the canonical
    # per-frame nesting (list[list[dict]]) that SAM3 / crop nodes expect (bboxes[frame] -> list of boxes).
    out = []
    for box in boxes:
        if not isinstance(box, dict) or box.get("nobbox"):
            continue
        x, y = box.get("x", 0.0), box.get("y", 0.0)
        bw, bh = box.get("w", 0.0), box.get("h", 0.0)
        if bw < 0:
            x += bw
            bw = -bw
        if bh < 0:
            y += bh
            bh = -bh
        out.append({"x": round(x * width), "y": round(y * height),
                    "width": round(bw * width), "height": round(bh * height)})
    return [out] if out else []


def _bg_image(image):
    # First frame of the optional reference image as PIL (preview background), else None.
    if image is None:
        return None
    try:
        return Image.fromarray((image[0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
    except Exception:
        return None


def _caption_to_boxes(cap):
    # Caption dict -> editor box list ({x,y,w,h, type, text, desc, palette}) for preview/bboxes.
    cd = cap.get("compositional_deconstruction") or {}
    boxes = []
    for el in (cd.get("elements") or []):
        if not isinstance(el, dict):
            continue
        box = {"type": "text" if el.get("type") == "text" else "obj",
               "text": el.get("text", "") or "", "desc": el.get("desc", "") or "",
               "palette": list(el.get("color_palette") or [])}
        bb = el.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            ymin, xmin, ymax, xmax = bb
            box.update(x=xmin / 1000.0, y=ymin / 1000.0,
                       w=(xmax - xmin) / 1000.0, h=(ymax - ymin) / 1000.0)
        else:                                                # no bbox: unplaced placeholder
            box.update(x=0.03, y=0.03, w=0.22, h=0.14, nobbox=True)
        boxes.append(box)
    return boxes


class Ideogram4PromptBuilderKJ(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram4PromptBuilderKJ",
            display_name="Ideogram 4 Prompt Builder KJ",
            category="KJNodes/text",
            search_aliases=["ideogram", "caption", "bbox", "prompt builder", "json prompt"],
            is_experimental=True,
            description="""
Visual prompt builder for Ideogram 4's structured JSON caption format.

Drag on the canvas to draw regions; select a region to set its type (obj/text),  
description, text, and color palette. Set the background and optional style fields  
as widgets. Outputs the assembled caption JSON string.  

bbox is normalized to a 0-1000 grid as [ymin, xmin, ymax, xmax]; width/height set
the canvas aspect ratio.

Canvas controls:
- Drag: draw a new region
- Ctrl/Cmd-drag: force-draw a new region even on top of an existing one
- Click: select a region · Alt-click: cycle overlapping regions
- Double-click: edit the description inline
- Right-click: region list (select / delete / duplicate / reorder, top = front)
- Del / Backspace: remove the selected region
- Ctrl/Cmd + C / V / D: copy / paste / duplicate the selected region
- bbox fields (px / out) next to obj/text are editable

Color swatches:
- Click: edit · Drag: reorder · Right-click: remove
- Hover + Ctrl/Cmd + C / V: copy / paste the hex
- "+": add a color (uses the clipboard color if it is one)

Toolbar:
- Live: use the live sampling preview as the background (and grab the final result)
- Grab BG / Clear BG: use the last generated image as the background
- brightness slider, token estimate, and Copy / Paste / Clear all""",
            inputs=[
                io.Int.Input("width", default=1024, min=64, max=16384, step=16,
                             tooltip="Canvas aspect width (also the pixel grid the bbox is measured in). Ideogram 4 needs multiples of 16."),
                io.Int.Input("height", default=1024, min=64, max=16384, step=16,
                             tooltip="Canvas aspect height (also the pixel grid the bbox is measured in). Ideogram 4 needs multiples of 16."),
                io.String.Input("high_level_description", multiline=True, default="",
                                tooltip="Optional one-line overview of the whole image (blank = omitted)."),
                io.String.Input("background", multiline=True, default="",
                                tooltip="Required scene background description."),
                io.DynamicCombo.Input("style", options=[
                    io.DynamicCombo.Option("none", []),
                    io.DynamicCombo.Option("photo", [
                        io.String.Input("photo", default=""),
                    ]),
                    io.DynamicCombo.Option("art_style", [
                        io.String.Input("art_style", default=""),
                    ]),
                ]),
                io.String.Input("aesthetics", default="", tooltip="Style descriptor (blank = omitted)."),
                io.String.Input("lighting", default="", tooltip="Style descriptor (blank = omitted)."),
                io.String.Input("medium", default="", tooltip="Style descriptor (blank = omitted)."),
                io.Image.Input("image", optional=True,
                               tooltip="Optional reference image shown as the editor background (and behind the preview)."),
                io.String.Input("import_json", default="", optional=True, force_input=True,
                                tooltip="Optional: a full caption JSON. When connected, it loads into the editor "
                                        "and drives the output per 'import_mode'."),
                io.String.Input("style_palette_data", default="", socketless=True, advanced=True,
                                tooltip="Serialized style color palette from the editor (managed by the node UI)."),
                io.String.Input("elements_data", default="", socketless=True, advanced=True,
                                tooltip="Serialized regions from the editor (managed by the node UI)."),
                io.Int.Input("bg_brightness", default=25, min=0, max=100, socketless=True, advanced=True,
                             tooltip="Background image brightness % (managed by the node UI slider)."),
                io.Combo.Input("import_mode", options=["when empty", "always"], default="when empty",
                               tooltip="How a wired import_json is used: 'when empty' only seeds the editor while "
                                       "it has no regions (then the editor wins, so you can edit); 'always' makes "
                                       "the wired JSON authoritative so its changes always propagate to the output."),
                io.String.Input("output_format", default="compact", socketless=True, advanced=True,
                                tooltip="Output JSON formatting (set via the editor toolbar): 'compact' (default, what "
                                        "Ideogram 4 expects) or 'pretty' (indented, for readability)."),
                io.String.Input("coord_mode", default="normalized", socketless=True, advanced=True,
                                tooltip="bbox coordinate space (set via the editor toolbar): 'normalized' (default, the "
                                        "0-1000 grid Ideogram 4 expects) or 'absolute' (pixels, scaled by width/height "
                                        "— NON-STANDARD for Ideogram, for other tools that want pixel coords)."),
                io.String.Input("bbox_order", default="yx", socketless=True, advanced=True,
                                tooltip="bbox axis order (set via the editor toolbar): 'yx' (default, Ideogram's "
                                        "[ymin,xmin,ymax,xmax]) or 'xy' ([xmin,ymin,xmax,ymax], the standard x1,y1,x2,y2 "
                                        "that Qwen-VL and most detectors use)."),
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="Optional pixel-space boxes ({x, y, width, height}) used to seed the "
                                             "editor's regions when it has none. Ignored once regions exist."),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
                io.Image.Output(display_name="preview"),
                io.BoundingBox.Output(display_name="bboxes"),
                io.Int.Output(display_name="width"),
                io.Int.Output(display_name="height"),
            ],
        )


    @classmethod
    def execute(cls, width, height, background, style,
                high_level_description="", aesthetics="", lighting="", medium="",
                style_palette_data="", elements_data="", import_json="", import_mode="when empty",
                output_format="pretty", coord_mode="normalized", bbox_order="yx", bboxes=None, image=None, bg_brightness=25) -> io.NodeOutput:
        if import_mode not in ("when empty", "always"):      # old workflows saved before this widget existed
            import_mode = "when empty"
        dump = _dumps if output_format == "pretty" else (lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")))
        # bbox scale: 0-1000 grid (Ideogram-standard) or absolute pixels (width/height) when coord_mode=="absolute".
        # bbox axis order: "yx" (Ideogram) or "xy" (Qwen/standard x1,y1,x2,y2).
        bsx, bsy = (width, height) if coord_mode == "absolute" else (1000, 1000)
        border = "xy" if bbox_order == "xy" else "yx"
        boxes = _parse_json_list(elements_data)
        boxes_seeded = False
        if not boxes and bboxes:
            boxes = _seed_boxes(bboxes, width, height, {"type": "obj", "text": "", "desc": "", "palette": []})
            boxes_seeded = bool(boxes)

        imported = _loads_caption(import_json)               # strict parse, then a lenient repair fallback

        kind = style["style"]                               # "none" | "photo" | "art_style"

        # Use the wired import_json directly per import_mode: "always" -> authoritative (its changes
        # always propagate); "when empty" -> only seed the editor while it has no regions, then the
        # editor wins so manual edits stick. The editor mirrors it via ui when used.
        used_import = imported is not None and (import_mode == "always" or not boxes)

        if used_import:
            caption = imported
            boxes = _caption_to_boxes(imported)
        else:
            caption = {}
            if high_level_description.strip():
                caption["high_level_description"] = high_level_description

            if kind != "none":
                # The verifier requires every style key present (in order) once a style is
                # chosen; only color_palette is conditional. Emit blanks rather than omit.
                sd = {"aesthetics": aesthetics, "lighting": lighting}
                # photo: ...photo, medium...  |  art_style: ...medium, art_style...  (key order)
                if kind == "photo":
                    sd["photo"] = style.get("photo", "")
                    sd["medium"] = medium
                else:
                    sd["medium"] = medium
                    sd["art_style"] = style.get("art_style", "")
                palette = _palette(_parse_json_list(style_palette_data))
                if palette:
                    sd["color_palette"] = palette
                caption["style_description"] = sd

            elements = []
            for box in boxes:
                if not isinstance(box, dict):
                    continue
                etype = "text" if box.get("type") == "text" else "obj"
                elem = {"type": etype}                      # key order matters
                if not box.get("nobbox"):                   # unplaced elements omit bbox
                    elem["bbox"] = _norm_bbox(box, bsx, bsy, border)
                if etype == "text":
                    elem["text"] = box.get("text", "")
                elem["desc"] = box.get("desc", "")
                palette = _palette(box.get("palette", []))
                if palette:
                    elem["color_palette"] = palette[:5]
                elements.append(elem)

            caption["compositional_deconstruction"] = {
                "background": background,
                "elements": elements,
            }
        # composite over the input image, else black
        preview = _render_preview(boxes, width, height, _bg_image(image), bg_brightness)

        # ui: send the resolved width/height so the editor canvas can follow connected
        # inputs; import_json (if wired) loads into the editor (output reflects editor only).
        ui = {"dims": [width, height]}
        if boxes_seeded:
            ui["boxes"] = [json.dumps(boxes)]
        if used_import:                                       # mirror the import in the editor (only when used)
            ui["caption"] = [_dumps(imported)]
        return io.NodeOutput(dump(caption), preview, _bbox_outputs(boxes, width, height), width, height, ui=ui)


# Ideogram 4.6 edit caption: one entry per box, the box type picks its list (and the entry's default type).
_EDIT_LISTS = {"change": ("content_change_instructions", "obj"), "keep": ("content_that_stay_the_same", "obj"),
               "change style": ("style_change_instructions", "style"), "keep style": ("style_that_stay_the_same", "style")}
_EDIT_COLORS = {"change": "#E6A23C", "keep": "#6CC06C", "change style": "#B37FEB", "keep style": "#46B4E6"}


def _edit_kind(box):
    return box.get("type") if box.get("type") in _EDIT_LISTS else "change"


def _position_words(box):
    # Placed box -> its position in words: the 3x3 cell of its centre, or "most of the image" when it covers half.
    # Mirrored by positionWords() in ideogram46_edit_prompt_builder.js.
    x, y, w, h = box.get("x", 0.0), box.get("y", 0.0), box.get("w", 0.0), box.get("h", 0.0)
    x1, x2 = (max(0.0, min(1.0, v)) for v in sorted((x, x + w)))
    y1, y2 = (max(0.0, min(1.0, v)) for v in sorted((y, y + h)))
    if (x2 - x1) * (y2 - y1) >= 0.5:
        return "covering most of the image"
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    col = "left" if cx < 1 / 3 else "right" if cx >= 2 / 3 else ""
    row = "top" if cy < 1 / 3 else "bottom" if cy >= 2 / 3 else ""
    if row and col:
        return f"in the {row} {col} of the image"
    if row:
        return f"at the {row} of the image"
    if col:
        return f"on the {col} side of the image"
    return "in the center of the image"


def _edit_caption(instruction, boxes, positions):
    # Mirrored by buildCaption() in ideogram46_edit_prompt_builder.js.
    cap = {"high_level_instruction": instruction.strip(), **{key: [] for key, _ in _EDIT_LISTS.values()}}
    for box in boxes:
        if not isinstance(box, dict):
            continue
        key, etype = _EDIT_LISTS[_edit_kind(box)]
        entry = {"type": box.get("etype") or etype}
        desc = box.get("desc", "") or ""
        if not box.get("nobbox"):                            # unplaced boxes carry no position
            if positions == "bbox":
                entry["bbox"] = _norm_bbox(box)
            elif positions == "words":
                words = _position_words(box)
                d = desc.rstrip()
                desc = (d[:-1] + ", " + words + "." if d.endswith(".") else d + ", " + words) if d else words
        entry["desc"] = desc
        cap[key].append(entry)
    return {"instruction_caption": cap}


def _instruction_to_boxes(cap):
    # Instruction caption -> editor boxes; entries without a bbox are unplaced placeholders.
    entries = [(kind, etype, e) for kind, (key, etype) in _EDIT_LISTS.items()
               if isinstance(cap.get(key), list) for e in cap[key]]
    boxes = []
    for i, (kind, etype, e) in enumerate(entries):
        if not isinstance(e, dict):
            continue
        box = {"type": kind, "desc": str(e.get("desc") or "")}
        if e.get("type") and e["type"] != etype:             # keep an unusual entry type ("text", ...)
            box["etype"] = str(e["type"])
        bb = e.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            ymin, xmin, ymax, xmax = bb
            box.update(x=xmin / 1000.0, y=ymin / 1000.0, w=(xmax - xmin) / 1000.0, h=(ymax - ymin) / 1000.0)
        else:
            k = i % 6
            box.update(x=0.03 + k * 0.035, y=0.03 + k * 0.035, w=0.22, h=0.14, nobbox=True)
        boxes.append(box)
    return boxes


class Ideogram46EditPromptBuilderKJ(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram46EditPromptBuilderKJ",
            display_name="Ideogram 4.6 Edit Prompt Builder KJ",
            category="KJNodes/text",
            search_aliases=["ideogram", "edit", "instruction caption", "bbox", "prompt builder", "json prompt"],
            is_experimental=True,
            description="""
Visual builder for the instruction caption Ideogram 4.6 edits with: a one-sentence
instruction plus what changes and what stays the same, for content and for style.

Connect the image being edited to 'image' and draw boxes over it. Each box is one
entry; its type picks the list: change / keep (content), change style / keep style.
Clear a box's bbox field to make it unplaced (an entry without a position, e.g.
"everything else stays the same").

'positions' sets how placed boxes reach the caption: 'bbox' (default) adds a 0-1000
[ymin, xmin, ymax, xmax] bbox to the entry, e.g. one box per "Move 'B' to this region.";
'words' appends where the box is ("in the top left of the image") instead; 'none' drops
the position. Templates and Copy save the output, so in 'words' or 'none' mode the
boxes come back unplaced.

Canvas controls are the same as in the Ideogram 4 builder; right-click lists the boxes.""",
            inputs=[
                io.Int.Input("width", default=1024, min=64, max=16384, step=16,
                             tooltip="Canvas aspect width; follows the connected image."),
                io.Int.Input("height", default=1024, min=64, max=16384, step=16,
                             tooltip="Canvas aspect height; follows the connected image."),
                io.String.Input("high_level_instruction", multiline=True, default="",
                                tooltip="The edit in one sentence, e.g. 'Make the car red.'"),
                io.Combo.Input("positions", options=["bbox", "words", "none"], default="bbox",
                               tooltip="How placed boxes are positioned in the caption: 'bbox' adds a 0-1000 "
                                       "[ymin, xmin, ymax, xmax] bbox, 'words' appends where the box is to its "
                                       "description, 'none' omits it."),
                io.Image.Input("image", optional=True,
                               tooltip="The image being edited, shown as the editor background (and behind the preview)."),
                io.String.Input("import_json", default="", optional=True, force_input=True,
                                tooltip="Optional instruction caption (e.g. the Ideogram 4.6 Magic Prompt output for an "
                                        "edit). When connected, it loads into the editor and drives the output per "
                                        "'import_mode'."),
                io.String.Input("elements_data", default="", socketless=True, advanced=True,
                                tooltip="Serialized boxes from the editor (managed by the node UI)."),
                io.Int.Input("bg_brightness", default=25, min=0, max=100, socketless=True, advanced=True,
                             tooltip="Background image brightness % (managed by the node UI slider)."),
                io.Combo.Input("import_mode", options=["when empty", "always"], default="when empty",
                               tooltip="How a wired import_json is used: 'when empty' only seeds the editor while "
                                       "it has no boxes (then the editor wins, so you can edit); 'always' makes "
                                       "the wired JSON authoritative."),
                io.String.Input("output_format", default="compact", socketless=True, advanced=True,
                                tooltip="Output JSON formatting (set via the editor toolbar): 'compact' (default) or "
                                        "'pretty' (indented, for readability)."),
                io.BoundingBox.Input("bboxes", optional=True, force_input=True,
                                     tooltip="Optional pixel-space boxes ({x, y, width, height}) used to seed the "
                                             "editor when it has no boxes. Ignored once boxes exist."),
            ],
            outputs=[
                io.String.Output(display_name="prompt"),
                io.Image.Output(display_name="preview"),
                io.BoundingBox.Output(display_name="bboxes"),
            ],
        )

    @classmethod
    def execute(cls, width, height, high_level_instruction, positions, elements_data="", import_json="",
                import_mode="when empty", output_format="compact", bboxes=None, image=None, bg_brightness=25) -> io.NodeOutput:
        if image is not None:                                # boxes are fractions of the edited image
            height, width = image.shape[1], image.shape[2]
        boxes = _parse_json_list(elements_data)
        boxes_seeded = False
        if not boxes and bboxes:
            boxes = _seed_boxes(bboxes, width, height, {"type": "change", "desc": ""})
            boxes_seeded = bool(boxes)

        imported = None
        if import_json and import_json.strip():
            imported = _loads_caption(import_json, "Ideogram46EditPromptBuilderKJ")
            imported = imported.get("instruction_caption", imported) if imported is not None else None
            if not isinstance(imported, dict) or not any(key in imported for key, _ in _EDIT_LISTS.values()):
                raise ValueError("import_json is not an Ideogram 4.6 instruction caption")
        used_import = imported is not None and (import_mode == "always" or not boxes)
        if used_import:
            high_level_instruction = str(imported.get("high_level_instruction") or "")
            boxes = _instruction_to_boxes(imported)

        caption = _edit_caption(high_level_instruction, boxes, positions)
        out = _dumps(caption) if output_format == "pretty" else json.dumps(caption, ensure_ascii=False, separators=(",", ":"))

        shown = [{**b, "palette": [_EDIT_COLORS[_edit_kind(b)]]} for b in boxes if isinstance(b, dict)]   # preview colors by list
        preview = _render_preview(shown, width, height, _bg_image(image), bg_brightness)
        ui = {"dims": [width, height]}
        if boxes_seeded:
            ui["boxes"] = [json.dumps(boxes)]
        if used_import:                                       # mirror the import in the editor (only when used)
            ui["caption"] = [_dumps({"instruction_caption": imported})]
        return io.NodeOutput(out, preview, _bbox_outputs(boxes, width, height), ui=ui)


# Ideogram 4 / 4.6 per-token prompt weighting, same mechanism as Krea2 and MOSS-Image. The DiT packs [text, references, image]
# with the text first, so a conditioning index is also its sequence position; 4.6 references only trim the text's trailing
# assistant tokens. The layer loop has no replace hook, so each attention.forward is wrapped to pass a per-call override.
def _ideogram4_weight_wrapper(pairs, text_len, name):
    from .model_optimization_nodes import _moss_weight_rows
    v_pos, v_fac = [p for p, vf, _ in pairs if vf != 1.0], [vf for _, vf, _ in pairs if vf != 1.0]
    k_pos, k_bias = [p for p, _, kb in pairs if kb != 0.0], [kb for _, _, kb in pairs if kb != 0.0]
    warned = set()
    def warn_once(key, msg):
        if key not in warned:
            warned.add(key)
            logging.warning(f"{name}: {msg}")
    def wrapper(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        weights = None
        if context is not None:    # the image-only uncond pass has no text
            B = x.shape[0]
            rows = _moss_weight_rows(transformer_options, B)
            if context.shape[1] != text_len:
                warn_once("len", f"conditioning length {context.shape[1]} is not this node's {text_len}; weighting skipped "
                                 "(wire this node's conditioning output to the sampler)")
            elif rows is None:
                warn_once("rows", "cond_or_uncond missing or uneven; cannot tell positive from negative, weighting skipped")
            elif rows:
                dev, dtype = x.device, x.dtype
                rows_t = torch.tensor(rows, device=dev)[:, None]
                v_idx = torch.tensor(v_pos, device=dev) if v_pos else None
                v_fac_t = torch.tensor(v_fac, device=dev, dtype=dtype)[:, None, None] if v_pos else None
                bias = None
                if k_pos:
                    bias = torch.zeros(B, 1, 1, text_len, device=dev, dtype=dtype)
                    bias[rows_t, 0, 0, torch.tensor(k_pos, device=dev)] = torch.tensor(k_bias, device=dev, dtype=dtype)
                weights = (rows_t, v_idx, v_fac_t, bias)
        transformer_options["ideogram4_token_weights"] = weights
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
    return wrapper

def _ideogram4_attn_override(weights, comfy_attention, prev):
    rows, v_idx, v_fac, bias = weights
    def override(func, q, k, v, heads, mask=None, **kwargs):
        # (B, heads, L, head_dim); v is this call's own tensor
        if v_idx is not None:
            v[rows, :, v_idx] = v[rows, :, v_idx] * v_fac.to(v.dtype)
        if bias is not None:
            m = torch.nn.functional.pad(bias, (0, k.shape[-2] - bias.shape[-1])).to(q.dtype)    # references and image keys get 0
            mask = m if mask is None else mask + m
        if prev is not None:
            return prev(func, q, k, v, heads, mask=mask, **kwargs)
        attention = comfy_attention.function if comfy_attention is not None else None    # keep the layer's own backend
        return (attention or func)(q, k, v, heads, mask=mask, **kwargs)
    return override

def _ideogram4_attn_forward(prev_forward, comfy_attention):
    def forward(x, attn_mask, freqs_cis, transformer_options={}):
        weights = transformer_options.get("ideogram4_token_weights")
        if weights is not None:
            transformer_options = {**transformer_options, "optimized_attention_override": _ideogram4_attn_override(
                weights, comfy_attention, transformer_options.get("optimized_attention_override"))}
        return prev_forward(x, attn_mask, freqs_cis, transformer_options=transformer_options)
    return forward


class Ideogram4PromptWeight(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Ideogram4PromptWeight",
            display_name="Ideogram 4 Prompt Weight",
            category="KJNodes/experimental",
            is_experimental=True,
            description="Per-token prompt weighting for Ideogram 4 and 4.6 via attention value scaling, same approach as Krea2 Prompt Weight. "
                        "(word:-1) removes a concept, (word:1.5) emphasizes it. [cat|fox] blends one prompt per option. Wire both outputs "
                        "to the sampler; 4.6 reference latents can be added to the conditioning as usual.",
            inputs=[
                io.Clip.Input("clip"),
                io.Model.Input("model"),
                io.String.Input("text", multiline=True, default="",
                                tooltip="Prompt with per-token weights in parentheses, e.g. (word:-1) removes/represses a concept, (word:2) "
                                        "emphasizes it, plain text = 1.0. weight<1 scales the token's attention VALUE (subtracts/removes at <0); "
                                        "weight>1 boosts how much the image ATTENDS to the token. [cat|fox:-1] blends one prompt per option, the "
                                        "number is that option's attention bias. Only positive conds are weighted, negative prompts pass through untouched."),
                io.Float.Input("strength", default=1.0, min=0.0, max=4.0, step=0.05,
                               tooltip="Global multiplier on the weighting effect. Effect compounds over all 34 layers; lower if results break up."),
            ],
            outputs=[io.Model.Output(display_name="model"), io.Conditioning.Output(display_name="conditioning")],
        )

    @classmethod
    def execute(cls, clip, model, text, strength) -> io.NodeOutput:
        from .model_optimization_nodes import _blend_token_weights, _QWEN_IM_START, _QWEN_USER, _QWEN_NL, _QWEN_IM_END
        import comfy.patcher_extension
        cond, pairs = _blend_token_weights(clip, text, strength, (_QWEN_IM_START, _QWEN_USER, _QWEN_NL, _QWEN_IM_END), "Ideogram4PromptWeight")
        if not pairs:
            return io.NodeOutput(model, cond)

        diffusion_model = model.get_model_object("diffusion_model")
        if not type(diffusion_model).__name__.startswith("Ideogram4"):
            raise ValueError("Ideogram4PromptWeight: model is not an Ideogram 4 diffusion model")

        model_clone = model.clone()
        model_clone.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "Ideogram4PromptWeight",
                                         _ideogram4_weight_wrapper(pairs, cond[0][0].shape[1], "Ideogram4PromptWeight"))
        for idx, layer in enumerate(diffusion_model.layers):
            key = f"diffusion_model.layers.{idx}.attention.forward"
            model_clone.add_object_patch(key, _ideogram4_attn_forward(model_clone.get_model_object(key), getattr(layer.attention, "comfy_attention", None)))
        return io.NodeOutput(model_clone, cond)
