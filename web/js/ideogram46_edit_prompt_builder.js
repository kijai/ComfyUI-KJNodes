import { registerPromptBuilder, ideoGrid, ideoFromEdges } from "./ideogram4_prompt_builder.js";

// Ideogram 4.6 edit caption (Ideogram46EditPromptBuilderKJ in nodes/ideogram4_nodes.py): {instruction_caption:
// {high_level_instruction, content_change_instructions, content_that_stay_the_same, style_change_instructions,
// style_that_stay_the_same}}, each list [{type, desc}]. One box per entry; the box type picks its list.

const LISTS = {
  "change": ["content_change_instructions", "obj"], "keep": ["content_that_stay_the_same", "obj"],
  "change style": ["style_change_instructions", "style"], "keep style": ["style_that_stay_the_same", "style"],
};
const COLORS = { "change": "#E6A23C", "keep": "#6CC06C", "change style": "#B37FEB", "keep style": "#46B4E6" };
const kindOf = (b) => (Object.hasOwn(LISTS, b.type) ? b.type : "change");

// Placed box -> its position in words; mirrors _position_words().
function positionWords(b) {
  const c = (v) => Math.max(0, Math.min(1, v));
  const x1 = c(Math.min(b.x, b.x + b.w)), x2 = c(Math.max(b.x, b.x + b.w));
  const y1 = c(Math.min(b.y, b.y + b.h)), y2 = c(Math.max(b.y, b.y + b.h));
  if ((x2 - x1) * (y2 - y1) >= 0.5) return "covering most of the image";
  const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const col = cx < 1 / 3 ? "left" : cx >= 2 / 3 ? "right" : "";
  const row = cy < 1 / 3 ? "top" : cy >= 2 / 3 ? "bottom" : "";
  if (row && col) return `in the ${row} ${col} of the image`;
  if (row) return `at the ${row} of the image`;
  if (col) return `on the ${col} side of the image`;
  return "in the center of the image";
}

registerPromptBuilder({
  nodeName: "Ideogram46EditPromptBuilderKJ",
  label: "Ideogram 4.6 edit",
  title: "Ideogram 4.6 edit editor",
  noun: "box",
  tplDir: "kjnodes/ideogram46_edit/templates",
  captionKey: "instruction_caption",                // a pasted/imported JSON must have it
  frontFirst: true,
  maxElemColors: 0,
  maxStyleColors: 0,
  format: "compact",
  indent: "    ",
  compactTip: "Compact output (what the model is given). Uncheck for pretty/indented.",
  tokenCap: 2048,
  typeToggle: Object.keys(LISTS),
  captionWidgets: ["high_level_instruction", "positions"],
  fields: [
    { key: "desc", placeholder: "what changes (as it should look after the edit), or what stays the same" },
  ],
  coords: {                                         // same order in both: ymin, xmin, ymax, xmax
    px: {
      hint: "ymin, xmin, ymax, xmax", title: "Pixel bbox (of the image): ymin, xmin, ymax, xmax — editable, clear to unplace",
      get: (b, W, H) => [Math.round(b.y * H), Math.round(b.x * W), Math.round((b.y + b.h) * H), Math.round((b.x + b.w) * W)],
      set: (n, W, H) => ideoFromEdges(n, W, H),
    },
    out: {
      hint: "ymin, xmin, ymax, xmax", title: "bbox on the 0–1000 grid, exported in 'bbox' positions mode: ymin, xmin, ymax, xmax — editable, clear to unplace",
      get: (b) => ideoGrid(b),
      set: (n) => ideoFromEdges(n, 1000, 1000),
    },
  },
  blankBox: () => ({ type: "change", desc: "" }),
  boxColor: (b) => COLORS[kindOf(b)],
  describe: (b, ed) => [b.etype && "type " + b.etype,
    b.nobbox ? "unplaced" : ed.getW("positions") === "words" && positionWords(b)].filter(Boolean).join(" · "),
  // Entries carry their list so elemToBox can set the box type.
  elements(cap) {
    const ic = cap.instruction_caption || {};
    return Object.entries(LISTS).flatMap(([kind, [key]]) =>
      (Array.isArray(ic[key]) ? ic[key] : []).map((e) => (e && typeof e === "object" ? { ...e, _kind: kind } : e)));
  },
  elemToBox(el, idx) {                              // mirrors _instruction_to_boxes()
    if (!el || typeof el !== "object") return null;
    const box = { type: el._kind, desc: String(el.desc || "") };
    if (el.type && el.type !== LISTS[el._kind][1]) box.etype = String(el.type);   // keep an unusual entry type
    const bb = el.bbox;
    if (Array.isArray(bb) && bb.length === 4) {
      const [ymin, xmin, ymax, xmax] = bb;
      Object.assign(box, { x: xmin / 1000, y: ymin / 1000, w: (xmax - xmin) / 1000, h: (ymax - ymin) / 1000 });
    } else {                                        // no bbox: unplaced placeholder, exported without a position
      const k = (idx || 0) % 6;
      Object.assign(box, { x: 0.03 + k * 0.035, y: 0.03 + k * 0.035, w: 0.22, h: 0.14, nobbox: true });
    }
    return box;
  },
  buildCaption(ed) {                                // mirrors _edit_caption()
    const positions = ed.getW("positions");
    const ic = { high_level_instruction: (ed.getW("high_level_instruction") || "").trim() };
    for (const [key] of Object.values(LISTS)) ic[key] = [];
    for (const b of ed.node._boxes) {
      const [key, etype] = LISTS[kindOf(b)];
      const entry = { type: b.etype || etype };
      let desc = b.desc || "";
      if (!b.nobbox) {                              // unplaced boxes carry no position
        if (positions === "bbox") entry.bbox = ideoGrid(b);
        else if (positions === "words") {
          const words = positionWords(b), d = desc.trimEnd();
          desc = d ? (d.endsWith(".") ? d.slice(0, -1) + ", " + words + "." : d + ", " + words) : words;
        }
      }
      entry.desc = desc;
      ic[key].push(entry);
    }
    return { instruction_caption: ic };
  },
  applyCaption(cap, ed) {
    ed.setW("high_level_instruction", (cap.instruction_caption || {}).high_level_instruction || "");
  },
});
