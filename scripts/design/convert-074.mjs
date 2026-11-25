#!/usr/bin/env node
// Converts RunMat design sources from the 0.7.2 syntax to the 0.7.4 syntax.
//
// The conversion is mechanical and keeps comments and layout wherever the form does not
// change. It is the core of the 0.7.4 "Convert" tool (decision 34): `convertDesignSource`
// takes one file's text and its dialect and returns the new text, and the command line
// rewrites design files, Markdown code fences and design sources embedded in Rust and
// TypeScript string literals.
//
//   node scripts/design/convert-074.mjs [--check] [--report] <file or folder>…
//
// `--check` writes nothing and exits 1 when a file would change. Every rule is listed in
// RULES below; `docs/design/language/converting-to-074.md` is the reader's guide to them.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const DIALECTS = ['part', 'assembly', 'drawing', 'circuit', 'circuit.layout', 'module'];

/** The rules this converter applies, in order, for the conversion guide. */
export const RULES = [
  ['header', 'The `runmat 0.7` and `std 1` header lines are removed.'],
  ['separators', '`;` between statements becomes a line break.'],
  ['flags', 'A word alone in a call turns an option on: `suppressed` becomes `suppressed = true`.'],
  ['expect', '`at_least_one` becomes `one_or_more`.'],
  ['export', '`publish` becomes `export`.'],
  ['camera', 'A part or assembly camera, `view hero = { … }`, becomes `camera hero = { … }`.'],
  ['spice_model', 'A circuit SPICE model, `model "X" = { … }`, becomes `spice_model "X" = { … }`.'],
  ['material', 'A material named by a string, `material = "material.pex"`, becomes the reference `material.pex`.'],
  ['analysis', 'A circuit analysis, `analysis x = ac { … }`, becomes `analysis x : ac = { … }`.'],
  ['variants', 'A tagged record, `placement = { placement = offset, offset = { … } }`, becomes a call, `placement = offset(…)`.'],
  ['records', 'A record written over several lines has one entry per line and no commas.'],
  ['connect', 'A circuit connection is a relation: `connect = [a, b]` becomes `connect [a, b]`.'],
  ['endpoint', 'An endpoint written as a string is a reference with quoted segments: `"R1.1"` becomes `R1."1"`, `"net.+5V"` becomes `net."+5V"`.'],
  ['assign', 'A body\'s own material is a relation: `material = { body = feature.x.body, material = material.pex }` becomes `assign material.pex to feature.x.body`.'],
  ['columns', 'A BOM column with no settings is a call: `{ column = { column = item } }` becomes `{ column = item() }`.'],
  ['paths', 'A design named from another folder names its file: `use part arm from "./parts" as a` becomes `use part arm from "./parts/arm.part" as a`, and `model = { part = arm, from = "../arm" }` becomes `model = { part = arm, from = "../arm/arm.part" }`. A design in the same folder and a package (`from hardware`) stay as written.'],
  ['circuit_imports', 'A circuit\'s or board\'s `use` lines become imports: `use circuit io` becomes `import { io } from "./io.circuit"`, `use sheet buck from "./power" as reg` becomes `import { buck as reg } from "./power"`, a library file `use "lib/parts.circuit"` becomes an import of the entries the file names (`import { "LDO-3V3", sot23 } from "lib/parts.circuit"`), and a folder `use "lib/conn" as conn` becomes `import * as conn from "lib/conn"`.'],
  ['imports', 'A design another file holds comes in through an import at the top of the file: `use part arm from "./parts/arm.part" as a { … }` becomes `import { arm } from "./parts/arm.part"` and `instance a : arm = { … }`, with `override <target> { … }` blocks gathered into `overrides = { <target> = { … } }` and `input.x = v` written `inputs = { x = v }`. A file-level `use material aluminum from "./materials"` becomes `import { aluminum } from "./materials"`, `use "./lib" as lib` becomes `import * as lib from "./lib"`, a drawing\'s `model = { part = arm, from = "./arm.part" }` becomes `model = arm`, an interface frame\'s `part = skeleton, from = "…"` becomes `part = skeleton`, and a fastener `family = { kind = part, name = hi_lok, from = "…" }` becomes `family = hi_lok`. A design in the same folder or a package is imported from its file.'],
  ['module', 'A library `.circuit` (footprints, symbols and parts, no circuit) becomes a `.module` file of the same name, and the imports that name it name the `.module`: `import { "LDO-3V3" } from "lib/parts.circuit"` becomes `import { "LDO-3V3" } from "lib/parts.module"`.'],
  ['materials', 'A `.fea` file that holds only `material` declarations becomes a `.module` of the same name, each material written as a record (`material copper { thermal { … } }` becomes `material copper = { thermal = { … } }`), and the imports that name the `.fea` file name the `.module`. A `.fea` file that also holds studies, meshes or geometry is left to the `.fea` converter.'],
  ['layout_circuit', 'A layout names the circuit it lays out: after `import { io } from "./io.circuit"`, the layout block starts with `circuit = io`.'],
  ['sheets', 'A drawing sheet is a scope that holds its views and tables: `sheet "1" = { format = a3, scale = [1, 2] }` and each `view` or `table` that says `sheet = "1"` become `sheet s1 { format = a3  scale = [1, 2]  view front = …  table bom = … }`, without the `sheet` arguments. A sheet named by a number takes the name `s<number>`; its number in the title block is its position.'],
  ['sheet_units', 'A drawing\'s sheet positions carry their unit and its scales are fractions: `at = [100, 80]` becomes `at = [100, 80] mm`, and `scale = [1, 2]` becomes `scale = 1/2`.'],
  ['board_units', 'In a layout, and in the footprints and symbols of circuits and modules, every length and angle carries its unit: `at = [10.5, 20]` becomes `at = [10.5, 20] mm`, `width = 0.25` becomes `width = 0.25 mm`, `rotation = 90` becomes `rotation = 90 deg`, and `rect([-1, -0.5], [1, 0.5])` becomes `rect([-1, -0.5] mm, [1, 0.5] mm)`.'],
  ['call_variants', 'A field that holds a variant in some records and a plain value in others writes the variant as a call, one with no fields included: `size = { size = iso, name = A3 }` becomes `size = iso(name = A3)`, `source = { source = scale }` becomes `source = scale()`, and `plane = { plane = explicit, … }`, `datum = { datum = feature, … }`, `at = { at = station, … }`, `select`, `tag`, `instance` and `curve` the same way.'],
  ['probe_pins', 'A simulation names its nets and pins by reference: `probe = ["net.+5V", "L1.1"]` becomes `probe = [net."+5V", L1."1"]`, and a measure, source or noise output written as text (`max = "RO.2"`) becomes a reference (`max = RO."2"`).'],
  ['routes', 'A layout writes each net\'s copper as one route: the `track`, `arc` and `via` statements of net `GND` become `route GND = { tracks = [ … ] vias = [ … ] }`, one track or via per line, and an arc is a track with `mid`. Copper with no net goes in one `route = { … }`. Routes follow the order the nets are declared in, the net-less route last.'],
  ['field_wiring', 'A part wired in the field says so in place of a package: `package = none` becomes `wiring = field`.'],
  ['no_hole', 'A footprint pad that goes through the board with no hole says so by name: `drill = none` becomes `drill = no_hole`.'],
  ['configuration_inputs', 'A configuration\'s input values go in its `inputs` record, apart from its own settings: `configuration long = { width = 120 mm, suppress = [feature.round], part_number = "BR-120" }` becomes `configuration long = { inputs = { width = 120 mm }, suppress = [feature.round], part_number = "BR-120" }`, and an assembly configuration\'s `overrides = { … }` becomes `inputs = { … }`.'],
  ['instance_inputs', 'An instance sets input values with `inputs = { … }`, the form a configuration uses: `configuration = { select = inputs, values = { side = 34 mm } }` on an instance becomes `inputs = { side = 34 mm }`.'],
  ['material_table', 'Every material a part or assembly names is declared in the project\'s `materials.module` and imported, since 0.7.4 has no built-in material table. Run it with `--only=material_table <project folder>…`, one folder per project: the rule writes `materials.module` in that folder with only the materials the project names, each with the density, display color and section lining the 0.7.2 table gave it (`material aluminum_2024 = { mass_density = 2780 kg/m^3, color = \"#c7ccd4\" }`), so masses, colors and section views do not change, and adds `import { aluminum_2024 } from "../materials.module"` to each file that names one. A name the table did not know gets an empty record (`material li_ion_cell = {}`), as its mass was unknown before. A material the module already declares keeps its declaration. An import from a source that does not exist (`import { aluminum } from "./materials"`) is moved to the project module. A material written as a label (`material = "Aluminum 6061"`) becomes a name (`material = material.aluminum_6061`), declared with the label as its `///` comment.'],
  ['placeholders', 'A footprint\'s text names a field in the one placeholder syntax: `text([0, 0] mm, "${REFERENCE}")` becomes `text([0, 0] mm, "{reference}")`, and `${VALUE}` becomes `{value}`. A literal brace in such a text is written `{{` or `}}`. A path such as `model = "${RUNMAT_3DMODELS}/x.step"` stays as written.'],
  ['component_type', 'A circuit component names its library entry as its type: `component U1 : "LDO-3V3"` becomes `component U1 : "LDO-3V3"`, and an alternate fitting\'s `part` becomes `device`.'],
];

// ---------------------------------------------------------------------------------------
// Tokens

const PUNCT2 = ['..', '==', '!=', '<=', '>='];

export function tokenize(text) {
  const tokens = [];
  let i = 0;
  const push = (kind, start) => tokens.push({ kind, text: text.slice(start, i), start, end: i });
  while (i < text.length) {
    const start = i;
    const c = text[i];
    if (c === '\n') {
      i++;
      push('nl', start);
    } else if (c === ' ' || c === '\t' || c === '\r') {
      while (i < text.length && ' \t\r'.includes(text[i])) i++;
      push('ws', start);
    } else if (c === '/' && text[i + 1] === '/') {
      while (i < text.length && text[i] !== '\n') i++;
      push('comment', start);
    } else if (c === '"' || c === "'") {
      i++;
      while (i < text.length && text[i] !== c && text[i] !== '\n') {
        if (text[i] === '\\') i++;
        i++;
      }
      if (text[i] === c) i++;
      push('string', start);
    } else if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(text[i + 1] ?? ''))) {
      while (i < text.length && /[0-9_]/.test(text[i])) i++;
      if (text[i] === '.' && text[i + 1] !== '.') {
        i++;
        while (i < text.length && /[0-9_]/.test(text[i])) i++;
      }
      if (/[eE]/.test(text[i] ?? '') && /[-+0-9]/.test(text[i + 1] ?? '')) {
        const save = i;
        i++;
        if (/[-+]/.test(text[i])) i++;
        if (/[0-9]/.test(text[i] ?? '')) {
          while (i < text.length && /[0-9]/.test(text[i])) i++;
        } else {
          i = save;
        }
      }
      push('number', start);
    } else if (/[\p{L}_°µ]/u.test(c)) {
      i += c.length;
      while (i < text.length && /[\p{L}\p{N}_]/u.test(text[i])) i++;
      push('ident', start);
    } else if (c === '+' && text.startsWith('+/-', i)) {
      i += 3;
      push('punct', start);
    } else {
      const two = text.slice(i, i + 2);
      i += PUNCT2.includes(two) ? 2 : 1;
      push('punct', start);
    }
  }
  return tokens;
}

const isTrivia = (t) => t.kind === 'ws' || t.kind === 'nl' || t.kind === 'comment';
const OPEN = { '{': '}', '[': ']', '(': ')' };

/** Index of the bracket closing the one at `open`, or -1. */
function closing(tokens, open) {
  let depth = 0;
  for (let i = open; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.kind !== 'punct') continue;
    if (t.text in OPEN) depth++;
    else if (t.text === '}' || t.text === ']' || t.text === ')') {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function nextSignificant(tokens, i) {
  while (i < tokens.length && isTrivia(tokens[i])) i++;
  return i;
}

function prevSignificant(tokens, i) {
  while (i >= 0 && isTrivia(tokens[i])) i--;
  return i;
}

/** The indentation of the line holding token `i`. */
function lineIndent(tokens, i) {
  let j = i;
  while (j > 0 && tokens[j - 1].kind !== 'nl') j--;
  return tokens[j] && tokens[j].kind === 'ws' ? tokens[j].text : '';
}

/**
 * Splits the inside of a bracket group into its items: separated by commas at depth zero,
 * and for records also by line breaks between complete entries. Each item is
 * `{ start, end }` over significant tokens (inclusive start, exclusive end), plus the
 * comment tokens that trail it on its line.
 */
function splitItems(tokens, open, close, record) {
  const items = [];
  let i = nextSignificant(tokens, open + 1);
  let start = i;
  let depth = 0;
  let lastSig = -1;
  const finish = (end) => {
    if (start < end && lastSig >= start) items.push({ start, end: lastSig + 1 });
  };
  for (; i < close; i++) {
    const t = tokens[i];
    if (t.kind === 'punct' && t.text in OPEN) depth++;
    else if (t.kind === 'punct' && (t.text === '}' || t.text === ']' || t.text === ')')) depth--;
    if (depth === 0 && t.kind === 'punct' && t.text === ',') {
      finish(i);
      start = nextSignificant(tokens, i + 1);
      lastSig = -1;
      continue;
    }
    if (record && depth === 0 && t.kind === 'nl' && lastSig >= start && entryComplete(tokens, lastSig)) {
      finish(i);
      start = nextSignificant(tokens, i + 1);
      lastSig = -1;
      continue;
    }
    if (!isTrivia(t)) lastSig = i;
  }
  finish(close);
  return items;
}

const CONTINUES = new Set(['=', '+', '-', '*', '/', '^', '..', '==', '!=', '<', '<=', '>', '>=', ',', ':', '±', '+/-', '@', '.']);

function entryComplete(tokens, last) {
  const t = tokens[last];
  return !(t.kind === 'punct' && (CONTINUES.has(t.text) || t.text in OPEN));
}

/** `key = value` inside a record item, or null. */
function entryParts(tokens, item) {
  const key = item.start;
  const eq = nextSignificant(tokens, key + 1);
  if (!(tokens[key].kind === 'ident' || tokens[key].kind === 'string')) return null;
  if (!(eq < item.end && tokens[eq].kind === 'punct' && tokens[eq].text === '=')) return null;
  return { key: tokens[key].text, keyIndex: key, valueStart: nextSignificant(tokens, eq + 1), valueEnd: item.end };
}

// ---------------------------------------------------------------------------------------
// The converter

/** Option words a call takes alone; each becomes `<word> = true`. */
export const FLAG_WORDS = new Set([
  'suppressed', 'through_all', 'both', 'include_fasteners', 'reverse', 'reversed', 'flip', 'flipped',
  'symmetric', 'merge', 'keep_tools', 'propagate', 'tangent_propagation', 'centered', 'closed',
  'periodic', 'hidden', 'construction', 'outer', 'inner', 'mirror', 'opposite', 'cap_ends',
  'thin', 'all', 'tangent', 'up_to_next', 'counterbore', 'countersink', 'blind_hole', 'outward',
  'follow_path',
]);

/** Calls whose positional words are operands, never option words. */
const OPERAND_CALLS = new Set([
  'horizontal', 'vertical', 'fix', 'coincident', 'parallel', 'perpendicular', 'tangent', 'equal',
  'distance', 'angle', 'radius', 'diameter', 'midpoint', 'concentric', 'symmetric', 'collinear',
  'point', 'subtract', 'union', 'intersect', 'edges_between', 'max', 'min', 'global', 'local',
  'rect', 'polygon', 'pad', 'query', 'name', 'tag', 'persistent_id',
]);

/** Keys whose values are variants tagged by the key itself (runmat-cad `TAG_FIELDS`). */
export const VARIANT_KEYS = new Set([
  'extent', 'mode', 'layout', 'seeds', 'profile', 'end', 'relief', 'rule', 'motion', 'hand',
  'placement', 'rotation', 'anchor', 'action', 'context', 'domain', 'grip', 'spacing', 'when',
  'column',
]);

/**
 * Keys that hold variants in some records and plain values in others (runmat-cad
 * `CALL_VARIANT_FIELDS`): their variants are always calls, one with no fields included.
 */
export const CALL_VARIANT_KEYS = new Set([
  'plane', 'at', 'select', 'size', 'source', 'datum', 'tag', 'instance', 'curve',
]);

/** Variants whose fields sit in one record named after the variant (runmat-cad `WRAPPED_VARIANTS`). */
const WRAPPED = new Set(['placement:offset']);

class Converter {
  constructor(text, dialect) {
    this.text = text;
    this.dialect = dialect;
    this.tokens = tokenize(text);
    this.applied = new Set();
  }

  run() {
    let text = this.text;
    text = this.removeHeader(text);
    this.tokens = tokenize(text);
    this.text = text;
    const out = this.emit(0, this.tokens.length, { scopeDepth: 0 });
    return out;
  }

  note(rule) {
    this.applied.add(rule);
  }

  removeHeader(text) {
    const lines = text.split('\n');
    let i = 0;
    let removed = false;
    while (i < lines.length && /^\s*(runmat\s+\S+|std\s+\S+)\s*$/.test(lines[i])) {
      i++;
      removed = true;
    }
    if (!removed) return text;
    while (i < lines.length && lines[i].trim() === '') i++;
    this.note('header');
    return lines.slice(i).join('\n');
  }

  /** Emits tokens [from, to) with the rules applied. */
  emit(from, to, ctx) {
    const t = this.tokens;
    let out = '';
    for (let i = from; i < to; i++) {
      const tok = t[i];
      // `;` between statements.
      if (tok.kind === 'punct' && tok.text === ';') {
        this.note('separators');
        out = out.replace(/[ \t]+$/, '');
        out += '\n' + lineIndent(t, i);
        i = nextSignificant(t, i + 1) - 1;
        // Keep a comment that followed on the same line.
        continue;
      }
      if (tok.kind === 'ident') {
        const handled = this.ident(i, to, ctx);
        if (handled) {
          out += handled.text;
          i = handled.next - 1;
          continue;
        }
      }
      if (tok.kind === 'string') {
        const prev = prevSignificant(t, i - 1);
        const key = prevSignificant(t, prev - 1);
        if (prev >= 0 && t[prev].text === '=' && key >= 0 && t[key].text === 'material') {
          const m = /^"material\.([A-Za-z_][A-Za-z0-9_]*)"$/.exec(tok.text);
          if (m) {
            this.note('material');
            out += `material.${m[1]}`;
            continue;
          }
        }
      }
      if (tok.kind === 'punct' && tok.text in OPEN) {
        const close = closing(t, i);
        if (close < 0 || close >= to) {
          out += tok.text;
          continue;
        }
        out += this.group(i, close, ctx);
        i = close;
        continue;
      }
      out += tok.text;
    }
    return out;
  }

  /** Statement words and value words that change. Returns `{ text, next }` or null. */
  ident(i, to, ctx) {
    const t = this.tokens;
    const word = t[i].text;
    const prev = prevSignificant(t, i - 1);
    const atStatement = prev < 0 || t[prev].kind === 'nl' || (t[prev].kind === 'punct' && (t[prev].text === '{' || t[prev].text === '}'))
      || this.startsLine(i);
    if (word === 'at_least_one') {
      this.note('expect');
      return { text: 'one_or_more', next: i + 1 };
    }
    if (!atStatement) return null;
    if (word === 'publish' && (this.dialect === 'part' || this.dialect === 'assembly')) {
      this.note('export');
      return { text: 'export', next: i + 1 };
    }
    const name = nextSignificant(t, i + 1);
    const after = nextSignificant(t, name + 1);
    if (word === 'view' && (this.dialect === 'part' || this.dialect === 'assembly')
      && t[after] && t[after].text === '=' && t[nextSignificant(t, after + 1)]?.text === '{') {
      this.note('camera');
      return { text: 'camera', next: i + 1 };
    }
    if (word === 'model' && this.dialect === 'circuit' && t[after] && t[after].text === '=') {
      this.note('spice_model');
      return { text: 'spice_model', next: i + 1 };
    }
    if (word === 'analysis' && this.dialect === 'circuit' && t[after] && t[after].text === '=') {
      // analysis x = ac { … }  →  analysis x : ac = { … }
      const kind = nextSignificant(t, after + 1);
      const open = nextSignificant(t, kind + 1);
      if (t[kind]?.kind === 'ident' && t[open]?.text === '{') {
        const close = closing(t, open);
        if (close > 0) {
          this.note('analysis');
          const head = `analysis ${t[name].text} : ${t[kind].text}`;
          if (nextSignificant(t, open + 1) === close) return { text: head, next: close + 1 };
          return { text: `${head} = ${this.group(open, close, ctx)}`, next: close + 1 };
        }
      }
    }
    return null;
  }

  startsLine(i) {
    const t = this.tokens;
    let j = i - 1;
    while (j >= 0 && t[j].kind === 'ws') j--;
    return j < 0 || t[j].kind === 'nl';
  }

  /** A bracket group from `open` to `close` inclusive. */
  group(open, close, ctx) {
    const t = this.tokens;
    const kind = t[open].text;
    const before = prevSignificant(t, open - 1);
    if (kind === '(') return this.call(open, close, ctx);
    if (kind === '{') {
      const isRecord = before >= 0 && t[before].kind === 'punct'
        && ['=', ',', '(', '[', ':'].includes(t[before].text);
      if (isRecord) {
        const key = t[before].text === '=' ? prevSignificant(t, before - 1) : -1;
        const keyText = key >= 0 && t[key].kind === 'ident' && VARIANT_KEYS.has(t[key].text)
          && (this.dialect === 'part' || this.dialect === 'assembly' || this.dialect === 'drawing') ? t[key].text : null;
        const variant = keyText ? this.variant(keyText, open, close, ctx) : null;
        if (variant !== null) return variant;
        return this.record(open, close, ctx);
      }
      const inSketch = ctx.inSketch || this.statementWord(open) === 'sketch';
      return '{' + this.emit(open + 1, close, { ...ctx, inSketch, scopeDepth: ctx.scopeDepth + 1 }) + '}';
    }
    return '[' + this.emitItems(open, close, ctx, new Set()) + ']';
  }

  /** A record: entries one per line when written over lines, without trailing commas. */
  record(open, close, ctx) {
    const t = this.tokens;
    const multiline = t.slice(open, close).some((tok) => tok.kind === 'nl');
    if (!multiline) return '{' + this.emit(open + 1, close, ctx) + '}';
    let out = '';
    for (let i = open + 1; i < close; i++) {
      const tok = t[i];
      if (tok.kind === 'punct' && tok.text in OPEN) {
        const c = closing(t, i);
        out += this.group(i, c, ctx);
        i = c;
        continue;
      }
      // A comma that ends a line inside the record goes.
      if (tok.kind === 'punct' && tok.text === ',') {
        let j = i + 1;
        while (j < close && (t[j].kind === 'ws' || t[j].kind === 'comment')) j++;
        if (j >= close || t[j].kind === 'nl') {
          if (j >= close) {
            // A trailing comma before `}` on the same line.
          }
          this.note('records');
          continue;
        }
      }
      out += this.emitOne(i, ctx);
    }
    return '{' + out + '}';
  }

  emitOne(i, ctx) {
    return this.emit(i, i + 1, ctx);
  }

  /**
   * `K = { K = V, … }` → `V(…)`; `K = { K = V, V = { … } }` → `V(…)` for the variants in
   * WRAPPED; `K = { K = V }` → `V`. Returns null when the record is not tagged by its key.
   */
  variant(key, open, close, ctx) {
    const t = this.tokens;
    const items = splitItems(t, open, close, true).map((item) => entryParts(t, item));
    if (!items.length || items.some((item) => item === null)) return null;
    const [first, ...rest] = items;
    if (first.key !== key) return null;
    const tagEnd = first.valueEnd;
    if (nextSignificant(t, first.valueStart + 1) < tagEnd) return null;
    const tagTok = t[first.valueStart];
    let variant;
    if (tagTok.kind === 'ident') variant = tagTok.text;
    else if (tagTok.kind === 'string' && /^"[A-Za-z_][A-Za-z0-9_]*"$/.test(tagTok.text)) variant = tagTok.text.slice(1, -1);
    else return null;
    if (rest.some((entry) => !/^[A-Za-z_][A-Za-z0-9_]*$/.test(entry.key) || entry.key === key)) return null;
    this.note('variants');
    if (!rest.length) return variant;
    if (WRAPPED.has(`${key}:${variant}`) && rest.length === 1 && rest[0].key === variant
      && t[rest[0].valueStart].text === '{' && closing(t, rest[0].valueStart) === rest[0].valueEnd - 1) {
      const innerOpen = rest[0].valueStart;
      const innerClose = rest[0].valueEnd - 1;
      const inner = splitItems(t, innerOpen, innerClose, true).map((item) => entryParts(t, item));
      if (inner.every((entry) => entry && /^[A-Za-z_][A-Za-z0-9_]*$/.test(entry.key))) {
        return this.callText(variant, inner, innerOpen, innerClose, open, ctx);
      }
    }
    return this.callText(variant, rest, open, close, open, ctx);
  }

  /** `variant(entries…)`, on one line when the record was, else one argument per line. */
  callText(variant, entries, open, close, anchor, ctx) {
    const t = this.tokens;
    const multiline = t.slice(open, close).some((tok) => tok.kind === 'nl');
    const args = entries.map((entry) => `${entry.key} = ${this.emit(entry.valueStart, entry.valueEnd, ctx).trim()}`);
    if (!multiline) return `${variant}(${args.join(', ')})`;
    const base = lineIndent(t, anchor);
    const inner = base + '    ';
    const lines = entries.map((entry, index) => {
      const value = this.reindent(entry.valueStart, entry.valueEnd, inner, ctx);
      return `${inner}${entry.key} = ${value},`;
    });
    return `${variant}(\n${lines.join('\n')}\n${base})`;
  }

  /** The emitted text of a value whose first line moves to `indent`; later lines shift with it. */
  reindent(start, end, indent, ctx) {
    const t = this.tokens;
    const text = this.emit(start, end, ctx).trim();
    if (!text.includes('\n')) return text;
    const old = lineIndent(t, start);
    const keyLine = old;
    const shift = indent.length - keyLine.length;
    return text.split('\n').map((line, index) => {
      if (index === 0) return line;
      if (shift >= 0) return ' '.repeat(shift) + line;
      const lead = line.match(/^ */)[0].length;
      return line.slice(Math.min(lead, -shift));
    }).join('\n');
  }

  /** A call's argument list: words alone that are option words become `word = true`. */
  call(open, close, ctx) {
    const t = this.tokens;
    const calleeIndex = prevSignificant(t, open - 1);
    const callee = calleeIndex >= 0 && t[calleeIndex].kind === 'ident' ? t[calleeIndex].text : null;
    const statementWord = this.statementWord(calleeIndex);
    // `boolean.union(…)` is a feature; a bare `union(…)` is a selection operand.
    const dot = calleeIndex >= 0 ? prevSignificant(t, calleeIndex - 1) : -1;
    const qualified = dot >= 0 && t[dot].text === '.' && t[prevSignificant(t, dot - 1)]?.text === 'boolean';
    const flagsAllowed = callee !== null && (qualified || !OPERAND_CALLS.has(callee)) && statementWord !== 'constrain';
    const items = flagsAllowed ? splitItems(t, open, close, false) : [];
    const flagItems = new Set(items
      .filter((item) => item.end === item.start + 1 && t[item.start].kind === 'ident'
        && FLAG_WORDS.has(t[item.start].text))
      .map((item) => item.start));
    return '(' + this.emitItems(open, close, ctx, flagItems) + ')';
  }

  /**
   * The inside of a call or a list. Option words in `flagItems` become `word = true`, and a
   * list written over several lines ends its last item with a comma.
   */
  emitItems(open, close, ctx, flagItems) {
    const t = this.tokens;
    const multiline = t.slice(open, close).some((tok) => tok.kind === 'nl');
    let commaAfter = -1;
    if (multiline) {
      const items = splitItems(t, open, close, false);
      const last = items[items.length - 1];
      if (last) {
        const after = nextSignificant(t, last.end);
        if (after >= close) commaAfter = last.end - 1;
      }
    }
    let out = '';
    for (let i = open + 1; i < close; i++) {
      const tok = t[i];
      if (flagItems.has(i)) {
        this.note('flags');
        out += `${tok.text} = true`;
      } else if (tok.kind === 'punct' && tok.text in OPEN) {
        const c = closing(t, i);
        out += this.group(i, c, ctx);
        i = c;
      } else {
        out += this.emitOne(i, ctx);
      }
      if (i === commaAfter) {
        this.note('records');
        out += ',';
      }
    }
    return out;
  }

  /** The first word of the statement holding token `i`. */
  statementWord(i) {
    const t = this.tokens;
    let j = i;
    let depth = 0;
    while (j > 0) {
      const tok = t[j - 1];
      if (tok.kind === 'punct' && (tok.text === ')' || tok.text === ']' || tok.text === '}')) depth++;
      if (tok.kind === 'punct' && tok.text in OPEN) {
        if (depth === 0 && tok.text === '{') break;
        depth = Math.max(0, depth - 1);
      }
      if (depth === 0 && tok.kind === 'nl') break;
      j--;
    }
    const first = nextSignificant(t, j);
    return t[first]?.kind === 'ident' ? t[first].text : null;
  }
}

/**
 * Rules that can run alone (`--only=<rule>`), for converting files that already hold every
 * earlier rule's form: a later rule then never rewrites a test input that keeps an old form
 * on purpose.
 */
const SINGLE_RULES = {
  sheets: { dialects: ['drawing'], apply: (text) => sheetsRule(text) },
  sheet_units: { dialects: ['drawing'], apply: (text) => sheetUnitsRule(text) },
  board_units: { dialects: ['circuit', 'circuit.layout', 'module'], apply: (text, dialect) => boardUnitsRule(text, dialect) },
  routes: { dialects: ['circuit.layout'], apply: (text) => routesRule(text) },
  call_variants: { dialects: ['part', 'assembly', 'drawing'], apply: (text) => callVariantsRule(text) },
  probe_pins: { dialects: ['circuit'], apply: (text) => probePinsRule(text) },
  // A file-level rule: `main` renames `.fea` material libraries and rewrites their importers.
  materials: { dialects: [], apply: (text) => text },
  instance_inputs: { dialects: ['assembly'], apply: (text) => instanceInputsRule(text) },
  configuration_inputs: { dialects: ['part', 'assembly'], apply: (text, dialect) => configurationInputsRule(text, dialect) },
  field_wiring: { dialects: ['circuit', 'module'], apply: (text) => fieldWiringRule(text) },
  no_hole: { dialects: ['circuit', 'module'], apply: (text) => noHoleRule(text) },
  placeholders: { dialects: ['circuit', 'circuit.layout', 'module'], apply: (text) => placeholdersRule(text) },
};

/** The one rule `--only` names, or null for all of them. */
let onlyRule = null;

/** Converts one design source. Returns `{ text, rules }`. */
export function convertDesignSource(text, dialect, file = null) {
  if (!DIALECTS.includes(dialect)) throw new Error(`unknown dialect ${dialect}`);
  if (onlyRule) {
    const single = SINGLE_RULES[onlyRule];
    if (!single) throw new Error(`--only takes one of ${Object.keys(SINGLE_RULES).join(', ')}`);
    if (!single.dialects.includes(dialect)) return { text, rules: [] };
    const out = single.apply(text, dialect);
    return { text: out, rules: out === text ? [] : [onlyRule] };
  }
  // A BOM column entry holds a variant tagged by its own key: `{ column = item() }`, so it
  // doesn't read as a record tagged by its first entry.
  text = text.replace(/\{ column = \{ column = ([a-z_]+) \} \}/g, (_, column) => `{ column = ${column}() }`);
  const converter = new Converter(text, dialect);
  // Sketch scopes never hold option words: mark them by pre-scan.
  let out = converter.run();
  if (dialect === 'circuit') {
    const typed = componentTypes(out);
    if (typed !== out) converter.note('component_type');
    out = typed;
    const related = connections(out);
    if (related.connect) converter.note('connect');
    if (related.endpoint) converter.note('endpoint');
    out = related.text;
  }
  if (dialect === 'part') {
    const assigned = assignments(out);
    if (assigned !== out) converter.note('assign');
    out = assigned;
  }
  if (dialect === 'circuit' || dialect === 'circuit.layout' || dialect === 'module') {
    const imported = circuitImportsRule(out, file, fileFolders);
    if (imported !== out) converter.note('circuit_imports');
    const modules = moduleImportsRule(imported, file, fileFolders);
    if (modules !== imported) converter.note('module');
    out = modules;
  }
  if (dialect === 'circuit' || dialect === 'module') {
    const wired = fieldWiringRule(out);
    if (wired !== out) converter.note('field_wiring');
    out = wired;
    const holes = noHoleRule(out);
    if (holes !== out) converter.note('no_hole');
    out = holes;
  }
  if (dialect === 'circuit' || dialect === 'circuit.layout' || dialect === 'module') {
    const filled = placeholdersRule(out);
    if (filled !== out) converter.note('placeholders');
    out = filled;
  }
  if (dialect === 'circuit') {
    const pins = probePinsRule(out);
    if (pins !== out) converter.note('probe_pins');
    out = pins;
  }
  if (dialect === 'circuit' || dialect === 'circuit.layout' || dialect === 'module') {
    const units = boardUnitsRule(out, dialect);
    if (units !== out) converter.note('board_units');
    out = units;
  }
  if (dialect === 'circuit.layout') {
    const named = layoutCircuitRule(out);
    if (named !== out) converter.note('layout_circuit');
    const routed = routesRule(named);
    if (routed !== named) converter.note('routes');
    out = routed;
  }
  if (dialect === 'drawing') {
    const scoped = sheetsRule(out);
    if (scoped !== out) converter.note('sheets');
    const units = sheetUnitsRule(scoped);
    if (units !== scoped) converter.note('sheet_units');
    out = units;
  }
  if (dialect === 'part' || dialect === 'assembly') {
    const configured = configurationInputsRule(out, dialect);
    if (configured !== out) converter.note('configuration_inputs');
    out = configured;
  }
  if (dialect === 'assembly') {
    const instances = instanceInputsRule(out);
    if (instances !== out) converter.note('instance_inputs');
    out = instances;
  }
  if (['part', 'assembly', 'drawing'].includes(dialect)) {
    const called = callVariantsRule(out);
    if (called !== out) converter.note('call_variants');
    out = called;
  }
  if (['part', 'assembly', 'drawing'].includes(dialect)) {
    // Designs in other folders by file first (needs the file's place), then imports.
    if (file) out = designPaths(out, file, fileFolders);
    const imported = importsRule(out, file, fileFolders);
    if (imported !== out) converter.note('imports');
    out = imported;
  }
  return { text: out, rules: [...converter.applied] };
}


/**
 * `component U1 : "X" = { … }` becomes `component U1 : "X" = { … }` (decision 38), with
 * the record left out when nothing else is in it. A `part` inside the component's record
 * (an alternate fitting) becomes `device`.
 */
export function componentTypes(text) {
  const t = tokenize(text);
  const sig = (i, step) => {
    let j = i + step;
    while (j >= 0 && j < t.length && (t[j].kind === 'ws' || t[j].kind === 'comment')) j += step;
    return j;
  };
  const edits = [];
  for (let i = 0; i < t.length; i++) {
    if (t[i].kind !== 'ident' || t[i].text !== 'component') continue;
    const before = sig(i, -1);
    if (before >= 0 && !(t[before].kind === 'nl' || t[before].text === '{')) continue;
    const name = sig(i, 1);
    if (!t[name] || !(t[name].kind === 'ident' || t[name].kind === 'string')) continue;
    const eq = sig(name, 1);
    if (!t[eq] || t[eq].text !== '=') continue;
    const open = sig(eq, 1);
    if (!t[open] || t[open].text !== '{') continue;
    const close = closing(t, open);
    if (close < 0) continue;
    // Entries at depth 1, and `part` keys deeper down.
    let depth = 0;
    let partKey = -1;
    for (let j = open; j <= close; j++) {
      const tok = t[j];
      if (tok.kind === 'punct' && tok.text in OPEN) depth++;
      else if (tok.kind === 'punct' && ['}', ']', ')'].includes(tok.text)) depth--;
      else if (tok.kind === 'ident' && tok.text === 'part' && t[sig(j, 1)]?.text === '=') {
        const prev = sig(j, -1);
        const atEntry = t[prev].text === '{' || t[prev].text === ',' || t[prev].kind === 'nl';
        if (!atEntry) continue;
        if (depth === 1) partKey = j;
        else edits.push({ start: tok.start, end: tok.end, text: 'device' });
      }
    }
    if (partKey < 0) continue;
    const valueStart = sig(sig(partKey, 1), 1);
    // The value runs to the next `,`, newline or the closing brace at depth 1.
    let valueEnd = valueStart;
    let d = 0;
    for (let j = valueStart; j < close; j++) {
      const tok = t[j];
      if (tok.kind === 'punct' && tok.text in OPEN) d++;
      else if (tok.kind === 'punct' && ['}', ']', ')'].includes(tok.text)) d--;
      if (d === 0 && (tok.text === ',' || tok.kind === 'nl')) break;
      if (tok.kind !== 'ws' && tok.kind !== 'comment') valueEnd = j;
    }
    const value = text.slice(t[valueStart].start, t[valueEnd].end);
    // Remove the entry with the separator after it (or before it, when it is last).
    let removeStart = t[partKey].start;
    let after = sig(valueEnd, 1);
    let removeEnd;
    if (t[after].text === ',') {
      after = sig(after, 1);
      removeEnd = t[after].kind === 'nl' ? t[after].start : t[after].start;
    } else if (t[after].kind === 'nl') {
      // One entry per line: drop the whole line.
      let lineStart = partKey;
      while (lineStart > 0 && t[lineStart - 1].kind === 'ws') lineStart--;
      removeStart = t[lineStart].start;
      removeEnd = t[after].end;
    } else {
      const prev = sig(partKey, -1);
      removeStart = t[prev].text === ',' ? t[prev].start : t[partKey].start;
      removeEnd = t[valueEnd].end;
    }
    const inner = (text.slice(t[open].end, removeStart) + text.slice(removeEnd, t[close].start)).trim();
    const typed = `component ${t[name].text} : ${value}`;
    if (inner === '') {
      edits.push({ start: t[i].start, end: t[close].end, text: typed });
    } else {
      edits.push({ start: t[i].start, end: t[name].end, text: typed });
      edits.push({ start: removeStart, end: removeEnd, text: '' });
    }
    // Nested edits inside an emptied record are dropped with it.
    if (inner === '') {
      for (let k = edits.length - 2; k >= 0; k--) {
        if (edits[k].start >= t[open].start && edits[k].end <= t[close].end) edits.splice(k, 1);
      }
    }
  }
  edits.sort((a, b) => b.start - a.start);
  let out = text;
  for (const e of edits) out = out.slice(0, e.start) + e.text + out.slice(e.end);
  return out;
}

const BARE_SEGMENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
const NOT_BARE_SEGMENT = new Set(['true', 'false', 'none', 'as', 'volatile']);

const segmentText = (segment) =>
  BARE_SEGMENT.test(segment) && !NOT_BARE_SEGMENT.has(segment) ? segment : JSON.stringify(segment);

/** The reference form of an endpoint string (`"R1.1"` → `R1."1"`), or null. */
export function endpointReference(text) {
  const dot = text.indexOf('.');
  if (dot <= 0 || dot === text.length - 1) return null;
  const head = text.slice(0, dot);
  const rest = text.slice(dot + 1);
  let segments;
  if (['bus', 'harness', 'instance'].includes(head)) {
    const second = rest.indexOf('.');
    if (second <= 0) return null;
    segments = [head, rest.slice(0, second), rest.slice(second + 1)];
  } else {
    segments = [head, rest];
  }
  // The last segment takes the rest of the path: a dotted pin of names stays bare (`U1.A.OUT`).
  return segments
    .map((segment, i) => (i === segments.length - 1 && segment.split('.').every((p) => segmentText(p) === p)
      ? segment
      : segmentText(segment)))
    .join('.');
}

const decodeString = (literal) => {
  try {
    return JSON.parse(literal);
  } catch {
    return null;
  }
};

/**
 * `connect = [ … ]` becomes the relation `connect [ … ]`, and endpoint strings inside
 * `connect` and `no_erc` lists and `bind` records become references with quoted segments.
 */
export function connections(text) {
  const t = tokenize(text);
  const sig = (i, step) => {
    let j = i + step;
    while (j >= 0 && j < t.length && isTrivia(t[j])) j += step;
    return j;
  };
  const edits = [];
  let connect = false;
  let endpoint = false;
  for (let i = 0; i < t.length; i++) {
    if (t[i].kind !== 'ident' || !['connect', 'no_erc', 'bind'].includes(t[i].text)) continue;
    const before = sig(i, -1);
    const word = t[i].text;
    const atEntry = before < 0 || ['{', ',', '}'].includes(t[before].text) || t[before].kind === 'nl'
      || text.slice(t[before].end, t[i].start).includes('\n');
    if (!atEntry) continue;
    let open = sig(i, 1);
    if (t[open]?.text === '=') {
      if (word === 'connect') {
        edits.push({ start: t[i].end, end: t[sig(open, 1)].start, text: ' ' });
        connect = true;
      }
      open = sig(open, 1);
    } else if (word !== 'connect') {
      continue;
    }
    if (!t[open] || !(t[open].text === '[' || t[open].text === '{')) continue;
    const close = closing(t, open);
    if (close < 0) continue;
    for (let j = open + 1; j < close; j++) {
      if (t[j].kind !== 'string') continue;
      // In a `bind` record only values are endpoints, never quoted keys.
      if (t[sig(j, 1)]?.text === '=') continue;
      // A quoted segment of a reference already (`U1."A.IN+"`).
      if (t[sig(j, -1)]?.text === '.') continue;
      const value = decodeString(t[j].text);
      const reference = value === null ? null : endpointReference(value);
      if (reference) {
        edits.push({ start: t[j].start, end: t[j].end, text: reference });
        endpoint = true;
      }
    }
    i = close;
  }
  edits.sort((a, b) => b.start - a.start);
  let out = text;
  for (const e of edits) out = out.slice(0, e.start) + e.text + out.slice(e.end);
  return { text: out, connect, endpoint };
}

/** `material = { body = B, material = M }` statements become `assign M to B`. */
export function assignments(text) {
  const t = tokenize(text);
  const sig = (i, step) => {
    let j = i + step;
    while (j >= 0 && j < t.length && isTrivia(t[j])) j += step;
    return j;
  };
  const edits = [];
  for (let i = 0; i < t.length; i++) {
    if (t[i].kind !== 'ident' || t[i].text !== 'material') continue;
    const before = sig(i, -1);
    if (before >= 0 && !(t[before].text === '{' || t[before].text === '}' || text.slice(t[before].end, t[i].start).includes('\n'))) continue;
    const eq = sig(i, 1);
    if (t[eq]?.text !== '=') continue;
    const open = sig(eq, 1);
    if (t[open]?.text !== '{') continue;
    const close = closing(t, open);
    if (close < 0) continue;
    const entries = {};
    let ok = true;
    for (const item of splitItems(t, open, close, true)) {
      const key = item.start;
      const eqAt = sig(key, 1);
      if (t[key]?.kind !== 'ident' || t[eqAt]?.text !== '=') { ok = false; break; }
      const valueStart = sig(eqAt, 1);
      entries[t[key].text] = text.slice(t[valueStart].start, t[item.end - 1].end);
    }
    const keys = Object.keys(entries);
    if (!ok || keys.length !== 2 || !entries.body || !entries.material) continue;
    edits.push({ start: t[i].start, end: t[close].end, text: `assign ${entries.material} to ${entries.body}` });
    i = close;
  }
  edits.sort((a, b) => b.start - a.start);
  let out = text;
  for (const e of edits) out = out.slice(0, e.start) + e.text + out.slice(e.end);
  return out;
}

// ---------------------------------------------------------------------------------------
// Designs named by file

const DESIGN_EXTENSIONS = ['part', 'assembly', 'drawing'];

/** Folder access on disk, for `designPaths`: `list(folder)` gives `[name, text]` pairs. */
export const fileFolders = {
  list(folder) {
    try {
      return fs.readdirSync(folder)
        .filter((name) => [...DESIGN_EXTENSIONS, 'circuit', 'module'].some((ext) => name.endsWith(`.${ext}`)))
        .map((name) => [name, fs.readFileSync(path.join(folder, name), 'utf8')]);
    } catch {
      return [];
    }
  },
  isDir(folder) {
    try {
      return fs.statSync(folder).isDirectory();
    } catch {
      return false;
    }
  },
  exists(file) {
    return fs.existsSync(file);
  },
};

/** Whether `text` (a design file) declares `kind name`: its own declaration, or a part file's output. */
function declares(text, kind, name) {
  const word = `(?:${kind}|${kind === 'part' ? 'output' : kind})`;
  return new RegExp(`^\\s*${word}\\s+${name}\\b`, 'm').test(text);
}

/**
 * The file a design reference names, relative to the folder `here`: `kind name` in the folder
 * `from` names (`here` when absent). Returns `null` when `from` is a package, a file already,
 * a project-root path or names nothing that declares the design.
 */
export function designFile(folders, here, kind, name, from) {
  if (from !== undefined) {
    if (!(from.startsWith('.') || from.startsWith('/') || from.includes('/'))) return null;
    if (from.startsWith('/')) return null;
    if (DESIGN_EXTENSIONS.some((ext) => from.endsWith(`.${ext}`))) return null;
  }
  // A design in the file's own folder needs no path.
  if (from === undefined) return null;
  const folder = path.join(here, from);
  if (!folders.isDir(folder)) return null;
  const files = folders.list(folder).filter(([file]) => file.endsWith(`.${kind}`));
  // Two files declaring the name in one folder are an error the reader reports: leave it.
  const found = files.filter(([, text]) => declares(text, kind, name));
  if (found.length !== 1) return null;
  let rel = path.relative(here, path.join(folder, found[0][0])).split(path.sep).join('/');
  if (!rel.startsWith('.')) rel = `./${rel}`;
  return rel;
}

/**
 * Names each design another file holds by that file (rule `paths`): occurrences
 * (`use part plate [from "<folder>"] as p`), drawing models (`model = { part = arm }`),
 * interface frames (`{ frame = interface, part = skeleton, … }`) and fastener families.
 * Needs the file's location; a reference that does not resolve is left as written.
 */
export function designPaths(text, file, folders) {
  const dialect = dialectOf(file);
  if (!['part', 'assembly', 'drawing'].includes(dialect)) return text;
  const here = path.dirname(file);
  const quoted = (rel) => JSON.stringify(rel);
  // `use <kind> <name> [from "<folder>"] [@ "<pin>"] as <alias>`
  let out = text.replace(
    /^(\s*use (part|assembly) ([A-Za-z_][A-Za-z0-9_]*))(?: from "([^"]*)")?(?=\s*(?:@|as\b))/gm,
    (whole, head, kind, name, from) => {
      const rel = designFile(folders, here, kind, name, from);
      return rel ? `${head} from ${quoted(rel)}` : whole;
    },
  );
  // `model = { part = arm[, from = "<folder>"] … }`
  out = out.replace(
    /(model = \{ (part|assembly) = ([A-Za-z_][A-Za-z0-9_]*))(?:, from = "([^"]*)")?(?=[ ,}])/g,
    (whole, head, kind, name, from) => {
      const rel = designFile(folders, here, kind, name, from);
      return rel ? `${head}, from = ${quoted(rel)}` : whole;
    },
  );
  // `{ frame = interface, part = skeleton[, from = "<folder>"], name = … }`
  out = out.replace(
    /(frame = interface, part = ([A-Za-z_][A-Za-z0-9_]*))(?:, from = "([^"]*)")?(?=[ ,}])/g,
    (whole, head, name, from) => {
      const rel = designFile(folders, here, 'part', name, from);
      return rel ? `${head}, from = ${quoted(rel)}` : whole;
    },
  );
  // `family = { kind = part, name = hi_lok[, from = "<folder>"] }`
  out = out.replace(
    /(family = \{ kind = (part|assembly), name = ([A-Za-z_][A-Za-z0-9_]*))(?:, from = "([^"]*)")?(?=[ ,}])/g,
    (whole, head, kind, name, from) => {
      const rel = designFile(folders, here, kind, name, from);
      return rel ? `${head}, from = ${quoted(rel)}` : whole;
    },
  );
  return out;
}

/** The folder a package (`hardware`, `a.b`) names from `here`: the nearest `+hardware` folder in `here` or above it. */
function packageFolder(folders, here, pkg) {
  const rel = pkg.split('.').map((seg) => `+${seg}`).join('/');
  let at = here;
  for (;;) {
    const candidate = path.join(at, rel);
    if (folders.isDir(candidate)) return candidate;
    const up = path.dirname(at);
    if (up === at || at === '.' || at === '') return null;
    at = up;
  }
}

const relPath = (here, target) => {
  let rel = path.relative(here, target).split(path.sep).join('/');
  if (!rel.startsWith('.')) rel = `./${rel}`;
  return rel;
};

/**
 * The path an import names `kind name` by, from the file in `here` (null when the file is not
 * known): `src` is the `from` as written (a quoted path, a package or none for the file's own
 * folder). A folder resolves to the file in it that declares the design when there is one.
 */
export function importPath(folders, here, kind, name, src) {
  const findIn = (folder) => {
    if (!folders.isDir(folder)) return null;
    const found = folders.list(folder).filter(([f, text]) => f.endsWith(`.${kind}`) && declares(text, kind, name));
    return found.length === 1 ? relPath(here, path.join(folder, found[0][0])) : null;
  };
  // A design in the file's own folder: its file when the folder is known, else the folder.
  if (src === undefined) {
    return (here !== null && findIn(here)) || '.';
  }
  if (src.startsWith('"')) {
    const from = JSON.parse(src);
    if (here === null || DESIGN_EXTENSIONS.some((ext) => from.endsWith(`.${ext}`)) || from.endsWith('.circuit') || from.startsWith('//')) return from;
    if (!['part', 'assembly', 'drawing', 'circuit'].includes(kind)) return from;
    return findIn(path.join(here, from)) || from;
  }
  // A package.
  if (here !== null) {
    const folder = packageFolder(folders, here, src);
    if (folder) return findIn(folder) || relPath(here, folder);
  }
  return `./+${src.split('.').join('/+')}`;
}

/**
 * Rule `imports`: `use` lines become imports at the top of the file, occurrences become
 * `instance` statements, and drawing models, interface frames and fastener families name their
 * design by the name its import gives. `file` is the file's path (null for an embedded source,
 * whose same-folder designs are taken to sit in `./<name>.<kind>`).
 */
export function importsRule(text, file, folders = fileFolders) {
  const here = file ? path.dirname(file) : null;
  const entries = []; // { name, from, pin, local } or { ns: alias, from, pin }
  const localOf = (name, from, pin, wanted) => {
    const same = entries.find((e) => !e.ns && e.name === name && e.from === from && e.pin === pin && (wanted === undefined || e.local === wanted));
    if (same) return same.local;
    const base = wanted ?? name;
    let local = base;
    for (let n = 2; entries.some((e) => (e.ns ?? e.local) === local); n++) local = `${base}_${n}`;
    entries.push({ name, from, pin, local });
    return local;
  };
  const lines = text.split('\n');
  const out = [];
  let firstUse = -1;
  let changed = false;
  const NAME = '[A-Za-z_][A-Za-z0-9_]*';
  const SRC = '("[^"]*"|[A-Za-z_][A-Za-z0-9_.]*)';
  const fileUse = new RegExp(`^use (part|assembly|drawing|circuit|material|function) (${NAME})(?: from ${SRC})?(?: @ ("[^"]*"))?(?: as (${NAME}))?\\s*$`);
  const folderUse = new RegExp(`^use ("[^"]*")(?: @ ("[^"]*"))? as (${NAME})\\s*$`);
  const occurrence = new RegExp(`^(\\s+)use (?:(part|assembly|circuit) (${NAME})(?: from ${SRC})?|(${NAME})\\.(part|assembly|circuit)\\.(${NAME}))(?: @ ("[^"]*"))? as (${NAME})(\\s*\\{)?\\s*(//.*)?$`);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m = folderUse.exec(line);
    if (m) {
      entries.push({ ns: m[3], from: JSON.parse(m[1]), pin: m[2] ? JSON.parse(m[2]) : undefined });
      if (firstUse < 0) firstUse = out.length;
      changed = true;
      continue;
    }
    m = fileUse.exec(line);
    if (m) {
      const [, kind, name, src, pin, alias] = m;
      localOf(name, importPath(folders, here, kind, name, src), pin ? JSON.parse(pin) : undefined, alias ?? name);
      if (firstUse < 0) firstUse = out.length;
      changed = true;
      continue;
    }
    m = occurrence.exec(line);
    if (!m) {
      out.push(line);
      continue;
    }
    changed = true;
    const [, indent, kind, name, src, ns, , nsName, pin, occ, brace, comment] = m;
    const type = ns ? `${ns}.${nsName}` : localOf(name, importPath(folders, here, kind, name, src), pin ? JSON.parse(pin) : undefined);
    const tail = comment ? ` ${comment}` : '';
    if (!brace) {
      out.push(`${indent}instance ${occ} : ${type}${tail}`);
      continue;
    }
    out.push(`${indent}instance ${occ} : ${type} = {${tail}`);
    // The block: fields stay as entries; override blocks gather into `overrides`.
    const inner = `${indent}    `;
    const overrides = [];
    let j = i + 1;
    for (; j < lines.length; j++) {
      const body = lines[j];
      if (body.startsWith(`${indent}}`)) break;
      const ov = new RegExp(`^${inner}override ("[^"]*"|${NAME}) \\{\\s*$`).exec(body);
      if (!ov) {
        if (overrides.length) {
          out.push(`${inner}overrides = {`, ...overrides.map((o) => `${inner}    ${o}`), `${inner}}`);
          overrides.length = 0;
        }
        out.push(body);
        continue;
      }
      const settings = [];
      const inputs = [];
      for (j++; j < lines.length && !lines[j].startsWith(`${inner}}`); j++) {
        const entry = lines[j].trim();
        if (!entry || entry.startsWith('//')) continue;
        const input = new RegExp(`^input\\.(${NAME}) = (.*)$`).exec(entry);
        if (input) inputs.push(`${input[1]} = ${input[2]}`);
        else settings.push(entry);
      }
      if (inputs.length) settings.push(`inputs = { ${inputs.join(', ')} }`);
      overrides.push(`${ov[1]} = { ${settings.join(', ')} }`);
    }
    if (overrides.length) out.push(`${inner}overrides = {`, ...overrides.map((o) => `${inner}    ${o}`), `${inner}}`);
    out.push(lines[j] ?? `${indent}}`);
    i = j;
  }
  let body = out.join('\n');
  // Drawing models, interface frames and fastener families.
  const designRef = (kind, name, from) => localOf(name, importPath(folders, here, kind, name, from === undefined ? undefined : JSON.stringify(from)));
  body = body.replace(new RegExp(`model = \\{ (part|assembly) = (${NAME})(?:, from = "([^"]*)")? \\}`, 'g'), (all, kind, name, from) => {
    changed = true;
    return `model = ${designRef(kind, name, from)}`;
  });
  body = body.replace(new RegExp(`frame = interface, part = (${NAME})(?:, from = "([^"]*)")?(?=[ ,}])`, 'g'), (all, name, from) => {
    changed = true;
    return `frame = interface, part = ${designRef('part', name, from)}`;
  });
  body = body.replace(new RegExp(`family = \\{ kind = (part|assembly), name = (${NAME})(?:, from = "([^"]*)")? \\}`, 'g'), (all, kind, name, from) => {
    changed = true;
    return `family = ${designRef(kind, name, from)}`;
  });
  if (!changed || !entries.length) return body;
  // One import line per path and pin, in the order the paths first appear.
  const groups = [];
  for (const e of entries) {
    const pin = e.pin === undefined ? '' : ` @ ${JSON.stringify(e.pin)}`;
    if (e.ns) {
      groups.push({ line: `import * as ${e.ns} from ${JSON.stringify(e.from)}${pin}` });
      continue;
    }
    const key = `${e.from}\u0000${pin}`;
    let group = groups.find((g) => g.key === key);
    if (!group) groups.push((group = { key, from: e.from, pin, specs: [] }));
    const spec = e.local === e.name ? e.name : `${e.name} as ${e.local}`;
    if (!group.specs.includes(spec)) group.specs.push(spec);
  }
  const importLines = groups.map((g) => g.line ?? `import { ${g.specs.join(', ')} } from ${JSON.stringify(g.from)}${g.pin}`);
  const result = body.split('\n');
  let at = firstUse;
  if (at < 0) {
    at = result.findIndex((l) => /^(part|assembly|drawing)\s+[A-Za-z_]/.test(l));
    if (at < 0) at = 0;
    result.splice(at, 0, ...importLines, '');
  } else {
    // Keep one blank line between the imports and what follows.
    result.splice(at, 0, ...importLines);
  }
  return result.join('\n');
}

/** Whether a `.circuit` source is a library: footprint, symbol or part declarations and no
 * `circuit` or `sheet`. Rule `module` renames such a file to `.module`. */
export function isLibrarySource(text) {
  return libraryNames(text).length > 0 && !/^\s*(?:circuit|sheet)\s/m.test(text);
}

/**
 * Rule `module`: an import from a library `.circuit` names the `.module` that file becomes
 * (`from "lib/parts.circuit"` → `from "lib/parts.module"`), and so does one whose `.circuit`
 * is already renamed. The path resolves from `file`'s folder.
 */
export function moduleImportsRule(text, file, folders = fileFolders) {
  if (!file) return text;
  const here = path.dirname(file);
  return text.replace(/^(import\s[^\n]*?\sfrom\s+)"([^"\n]*)\.circuit"/gm, (whole, head, stem) => {
    if (stem.startsWith('/')) return whole;
    const target = path.join(here, `${stem}.circuit`);
    const entries = folders.list(path.dirname(target));
    const circuit = entries.find(([f]) => f === path.basename(target));
    const module = entries.find(([f]) => f === `${path.basename(stem)}.module`);
    const library = circuit ? isLibrarySource(circuit[1]) : Boolean(module);
    return library ? `${head}"${stem}.module"` : whole;
  });
}

/**
 * Rule `layout_circuit`: a layout block starts with `circuit = <name>`, the local name of the
 * circuit its first import gives, when it doesn't name its circuit yet.
 */
export function layoutCircuitRule(text) {
  if (/^[ \t]*circuit\s*=/m.test(text)) return text;
  const imp = /^import\s*\{\s*("(?:[^"\\]|\\.)*"|[A-Za-z_][A-Za-z0-9_]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?/m.exec(text);
  if (!imp) return text;
  const name = imp[2] ?? imp[1];
  return text.replace(/^(layout\s+(?:"[^"\n]*"|[A-Za-z_][A-Za-z0-9_]*)\s*\{[ \t]*\r?\n)/m, (open) => `${open}    circuit = ${name}\n`);
}

/**
 * Rule `call_variants`: `K = { K = V, … }` for a key of CALL_VARIANT_KEYS becomes
 * `K = V(…)`, and `K = { K = V }` becomes `K = V()`. The innermost record goes first.
 */
export function callVariantsRule(text) {
  for (;;) {
    const t = tokenize(text);
    let edit = null;
    for (let i = t.length - 1; i >= 0 && !edit; i--) {
      if (t[i].kind !== 'punct' || t[i].text !== '{') continue;
      const eq = prevSignificant(t, i - 1);
      if (eq < 0 || t[eq].kind !== 'punct' || t[eq].text !== '=') continue;
      const k = prevSignificant(t, eq - 1);
      if (k < 0 || t[k].kind !== 'ident' || !CALL_VARIANT_KEYS.has(t[k].text)) continue;
      const close = closing(t, i);
      if (close < 0) continue;
      const items = splitItems(t, i, close, true).map((item) => entryParts(t, item));
      if (!items.length || items.some((item) => item === null)) continue;
      const [first, ...rest] = items;
      if (first.key !== t[k].text || nextSignificant(t, first.valueStart + 1) < first.valueEnd) continue;
      const tag = t[first.valueStart];
      if (tag.kind !== 'ident') continue;
      if (rest.some((entry) => !/^[A-Za-z_][A-Za-z0-9_]*$/.test(entry.key) || entry.key === first.key)) continue;
      const args = rest.map((entry) => `${entry.key} = ${text.slice(t[entry.valueStart].start, t[entry.valueEnd - 1].end).trim()}`);
      edit = [t[i].start, t[close].end, `${tag.text}(${args.join(', ')})`];
    }
    if (!edit) return text;
    text = text.slice(0, edit[0]) + edit[2] + text.slice(edit[1]);
  }
}

/** Simulation keys whose values name a net or a pin. */
const SIM_REF_KEYS = new Set([
  'p', 'n', 'output', 'reference', 'value', 'max', 'min', 'peak_to_peak', 'average', 'rms', 'final',
  'rise_time', 'settling', 'overshoot', 'bandwidth', 'peak_frequency', 'q', 'unity_gain',
  'phase_margin', 'gain', 'phase', 'output_noise', 'input_noise', 'noise_density',
]);

/** `"net.+5V"` → `net."+5V"`, `"R1.2"` → `R1."2"`; null when the text names neither. */
function simReference(raw) {
  let inner;
  try { inner = JSON.parse(raw); } catch { return null; }
  const bare = (s) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(s);
  const dot = inner.indexOf('.');
  if (dot <= 0 || dot === inner.length - 1) return null;
  const head = inner.slice(0, dot);
  const rest = inner.slice(dot + 1);
  if (!bare(head)) return null;
  if (head === 'net') return `net.${bare(rest) ? rest : JSON.stringify(rest)}`;
  if (['port', 'bus', 'harness', 'instance'].includes(head)) return null;
  return `${head}.${rest.split('.').every(bare) ? rest : JSON.stringify(rest)}`;
}

/** The keys a part configuration keeps for itself; every other key is an input's value. */
const CONFIGURATION_KEYS = new Set(['inputs', 'suppress', 'features', 'part_number', 'description', 'properties']);

/**
 * `{ a, b }` on one line when it fits at `indent`, else one entry per line. `shift` indents
 * an entry's own continuation lines further (entries moved one record deeper).
 */
function printedRecord(entries, indent, shift = '') {
  const inline = `{ ${entries.join(', ')} }`;
  if (!inline.includes('\n') && indent.length + inline.length <= 92) return inline;
  const inner = `${indent}    `;
  return `{\n${entries.map((entry) => `${inner}${entry.replace(/\n/g, `\n${shift}`)}`).join('\n')}\n${indent}}`;
}

/**
 * Rule `configuration_inputs`: a part configuration's input values move into its `inputs`
 * record, written first, and the reserved keys (`suppress`, `features`, `part_number`,
 * `description`, `properties`) stay where they are. An assembly configuration's `overrides`
 * record is renamed `inputs`.
 */
/** Rule `instance_inputs`: an instance's `configuration = { select = inputs, values = { … } }`
 * becomes `inputs = { … }`, on one line or over several. */
export function instanceInputsRule(text) {
  // Only an instance field: a line of its own (a mirror's `hand = opposite(…, configuration = …)`
  // keeps its configuration).
  let out = text.replace(/^(\s*)configuration = \{ select = inputs, values = (\{[^{}]*\}) \}[ \t]*$/gm, '$1inputs = $2');
  const lines = out.split('\n');
  const result = [];
  for (let i = 0; i < lines.length; i++) {
    const open = /^(\s*)configuration = \{\s*$/.exec(lines[i]);
    const oneValues = open && /^\s*select = inputs\s*$/.test(lines[i + 1] ?? '') ? /^\s*values = (\{.*\})\s*$/.exec(lines[i + 2] ?? '') : null;
    if (oneValues && new RegExp(`^${open[1]}\\}\\s*$`).test(lines[i + 3] ?? '')) {
      result.push(`${open[1]}inputs = ${oneValues[1]}`);
      i += 3;
      continue;
    }
    if (open && /^\s*select = inputs\s*$/.test(lines[i + 1] ?? '') && /^\s*values = \{\s*$/.test(lines[i + 2] ?? '')) {
      const indent = open[1];
      const inner = /^(\s*)/.exec(lines[i + 2])[1];
      let j = i + 3;
      const body = [];
      while (j < lines.length && !new RegExp(`^${inner}\\}\\s*$`).test(lines[j])) body.push(lines[j++]);
      // lines[j] closes `values`; the next line closes `configuration`.
      if (j + 1 < lines.length && new RegExp(`^${indent}\\}\\s*$`).test(lines[j + 1])) {
        result.push(`${indent}inputs = {`);
        const shift = inner.length - indent.length;
        for (const line of body) result.push(line.startsWith(' '.repeat(shift)) ? line.slice(shift) : line);
        result.push(`${indent}}`);
        i = j + 1;
        continue;
      }
    }
    result.push(lines[i]);
  }
  return result.join('\n');
}

export function configurationInputsRule(text, dialect) {
  for (;;) {
    const t = tokenize(text);
    let edit = null;
    for (let i = 0; i < t.length && !edit; i++) {
      if (t[i].kind !== 'ident' || t[i].text !== 'configuration') continue;
      const before = prevSignificant(t, i - 1);
      if (before >= 0 && !(t[before].kind === 'punct' && t[before].text === '{') && !t.slice(before + 1, i).some((x) => x.kind === 'nl')) continue;
      const name = nextSignificant(t, i + 1);
      if (!(t[name]?.kind === 'ident' || t[name]?.kind === 'string')) continue;
      const eq = nextSignificant(t, name + 1);
      if (!(t[eq]?.kind === 'punct' && t[eq].text === '=')) continue;
      const open = nextSignificant(t, eq + 1);
      if (!(t[open]?.kind === 'punct' && t[open].text === '{')) continue;
      const close = closing(t, open);
      if (close < 0) continue;
      const items = splitItems(t, open, close, true).map((item) => entryParts(t, item));
      if (items.some((item) => item === null)) continue;
      const slice = (a, b) => text.slice(t[a].start, t[b - 1].end);
      if (dialect === 'assembly') {
        const overrides = items.find((item) => item.key === 'overrides');
        if (overrides) edit = [t[overrides.keyIndex].start, t[overrides.keyIndex].end, 'inputs'];
        continue;
      }
      const inputs = items.filter((item) => !CONFIGURATION_KEYS.has(item.key));
      if (!inputs.length || items.some((item) => item.key === 'inputs')) continue;
      const indent = lineIndent(t, i);
      const inputText = printedRecord(inputs.map((item) => `${slice(item.keyIndex, item.valueEnd)}`), `${indent}    `, '    ');
      const rest = items.filter((item) => CONFIGURATION_KEYS.has(item.key)).map((item) => slice(item.keyIndex, item.valueEnd));
      const record = printedRecord([`inputs = ${inputText}`, ...rest], indent);
      edit = [t[open].start, t[close].end, record];
    }
    if (!edit) return text;
    text = text.slice(0, edit[0]) + edit[2] + text.slice(edit[1]);
  }
}

/**
 * Rule `field_wiring`: a part with no footprint writes `wiring = field` in place of
 * `package = none` (decision 24a: design files have no `none`).
 */
export function fieldWiringRule(text) {
  return text.replace(/\bpackage(\s*)=(\s*)(?:none|"none")(?![\w"])/g, 'wiring$1=$2field');
}

/**
 * Rule `no_hole`: a through pad with no hole writes `drill = no_hole` in place of
 * `drill = none` (owner decision Q3, 2026-11-23: design files have no `none`).
 */
export function noHoleRule(text) {
  return text.replace(/\bdrill(\s*)=(\s*)(?:none|"none")(?![\w"])/g, 'drill$1=$2no_hole');
}

/**
 * Rule `placeholders`: the text of a footprint graphic, `text(<at>, "<text>")`, in the one
 * placeholder syntax. `${NAME}` becomes `{name}`; a literal brace is doubled.
 */
export function placeholdersRule(text) {
  return text.replace(/(\btext\(\s*\[[^\]]*\][^,]*,\s*)"((?:[^"\\]|\\.)*)"/g, (whole, head, body) => {
    if (!body.includes('${')) return whole;
    let out = '';
    for (let i = 0; i < body.length; ) {
      const m = /^\$\{([A-Za-z0-9_]+)\}/.exec(body.slice(i));
      if (m) {
        out += `{${m[1].toLowerCase()}}`;
        i += m[0].length;
      } else {
        const c = body[i];
        out += c === '{' || c === '}' ? c + c : c;
        i += 1;
      }
    }
    return `${head}"${out}"`;
  });
}

/**
 * Rule `probe_pins`: in a circuit's `simulation` blocks, a net or pin written as text in a
 * `probe` list or as a source's, noise analysis's or measure's net becomes a reference.
 */
export function probePinsRule(text) {
  const t = tokenize(text);
  const edits = [];
  for (let s = 0; s < t.length; s++) {
    if (t[s].kind !== 'ident' || t[s].text !== 'simulation') continue;
    let open = s + 1;
    while (open < t.length && !(t[open].kind === 'punct' && t[open].text === '{')) open++;
    const close = closing(t, open);
    if (close < 0) break;
    for (let i = open; i < close; i++) {
      if (t[i].kind !== 'string') continue;
      const before = prevSignificant(t, i - 1);
      let wanted = false;
      if (t[before]?.text === '=') {
        wanted = SIM_REF_KEYS.has(t[prevSignificant(t, before - 1)]?.text);
      } else if (t[before]?.text === '[' || t[before]?.text === ',') {
        // An item of `probe = [ … ]`.
        let depth = 0;
        let j = i;
        for (; j > open; j--) {
          if (t[j].kind !== 'punct') continue;
          if (t[j].text === ']' || t[j].text === ')' || t[j].text === '}') depth++;
          else if (t[j].text === '[' || t[j].text === '(' || t[j].text === '{') {
            if (depth === 0) break;
            depth--;
          }
        }
        const eq = prevSignificant(t, j - 1);
        wanted = t[j]?.text === '[' && t[eq]?.text === '=' && t[prevSignificant(t, eq - 1)]?.text === 'probe';
      }
      if (!wanted) continue;
      const reference = simReference(t[i].text);
      if (reference) edits.push([t[i].start, t[i].end, reference]);
    }
    s = close;
  }
  for (const [a, b, r] of edits.reverse()) text = text.slice(0, a) + r + text.slice(b);
  return text;
}

/** A one-line copper statement of a layout: indent, word, net (as written) and record. */
const COPPER_LINE = /^([ \t]*)(track|arc|via)(?:[ \t]+("(?:[^"\\\n]|\\.)*"|[A-Za-z_][A-Za-z0-9_.]*))?[ \t]*=[ \t]*(\{.*\})[ \t]*$/;

/**
 * Rule `routes`: a layout's `track`, `arc` and `via` statements become one
 * `route <net> = { tracks = [ … ] vias = [ … ] }` per net, written where the first copper
 * statement was, one record per line; comment lines directly above a statement move with it.
 * Routes follow the order of the nets' declarations; net-less statements go in one
 * `route = { … }`, last. Statements written over several lines are left for the reader to report.
 */
export function routesRule(text) {
  const lines = text.split('\n');
  const routes = new Map(); // net as written ('' for none) → { tracks: [], vias: [] }
  let first = -1;
  let indent = '';
  const keep = [];
  let comments = [];
  for (const line of lines) {
    if (/^[ \t]*\/\//.test(line)) {
      comments.push(line);
      continue;
    }
    const m = COPPER_LINE.exec(line);
    if (!m) {
      keep.push(...comments.splice(0), line);
      continue;
    }
    const [, ind, word, net = '', record] = m;
    if (first < 0) {
      first = keep.length;
      indent = ind;
    }
    if (!routes.has(net)) routes.set(net, { tracks: [], vias: [] });
    const list = word === 'via' ? routes.get(net).vias : routes.get(net).tracks;
    for (const c of comments.splice(0)) list.push({ comment: c.trim() });
    list.push({ record });
  }
  keep.push(...comments);
  if (first < 0) return text;
  // Routes go in the order the nets are declared, the net-less route last.
  const declared = [];
  for (const line of lines) {
    const m = /^[ \t]*net[ \t]+("(?:[^"\\\n]|\\.)*"|[A-Za-z_][A-Za-z0-9_.]*)/.exec(line);
    if (m) declared.push(m[1]);
  }
  const rank = (net) => (net === '' ? Infinity : declared.indexOf(net) < 0 ? declared.length : declared.indexOf(net));
  const ordered = [...routes.entries()].sort((a, b) => rank(a[0]) - rank(b[0]));
  const unit = '    ';
  const block = [];
  for (const [net, { tracks, vias }] of ordered) {
    block.push(`${indent}route${net ? ` ${net}` : ''} = {`);
    for (const [key, items] of [['tracks', tracks], ['vias', vias]]) {
      if (!items.some((x) => x.record)) continue;
      block.push(`${indent}${unit}${key} = [`);
      for (const x of items) {
        block.push(`${indent}${unit}${unit}${x.record ? `${x.record},` : x.comment}`);
      }
      block.push(`${indent}${unit}]`);
    }
    block.push(`${indent}}`);
  }
  keep.splice(first, 0, ...block);
  return keep.join('\n');
}

/** A sheet's scope name from its old quoted name: `"1"` → `s1`, `detail` → `detail`. */
export function sheetName(raw) {
  const name = raw.startsWith('"') ? JSON.parse(raw) : raw;
  if (/^[0-9]+$/.test(name)) return `s${name}`;
  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) return name;
  const cleaned = name.replace(/[^A-Za-z0-9_]+/g, '_');
  return /^[A-Za-z_]/.test(cleaned) ? cleaned : `s${cleaned}`;
}

/** Keys whose numbers are lengths in boards, packages, footprints and symbols. */
const BOARD_LENGTH_KEYS = new Set([
  'at', 'from', 'to', 'mid', 'center', 'points', 'outline', 'cutout', 'holes', 'polygon', 'size',
  'drill', 'diameter', 'slot', 'width', 'radius', 'thickness', 'opening', 'clearance', 'keepout',
  'min_width', 'thermal_gap', 'spoke_width', 'max_height', 'offset', 'delta', 'chamfer',
  'mask_expand', 'paste_expand', 'height', 'length', 'track', 'via_diameter', 'annular',
  'hole_to_hole', 'copper_to_edge', 'silk_to_pad', 'microvia_drill', 'track_width',
]);
/** Keys whose numbers are angles. */
const BOARD_ANGLE_KEYS = new Set(['rotation', 'angle']);
/** Drawing calls whose positional arguments are points or lengths. */
const BOARD_GRAPHIC_CALLS = new Set(['line', 'rect', 'circle', 'arc', 'polygon', 'text']);

/**
 * Rule `board_units`: in a layout, and in the footprints and symbols of circuits and modules,
 * every length and angle carries its unit. `at = [10.5, 20]` becomes `at = [10.5, 20] mm`,
 * `width = 0.25` becomes `width = 0.25 mm`, `rotation = 90` becomes `rotation = 90 deg`, and
 * `rect([-1, -0.5], [1, 0.5])` becomes `rect([-1, -0.5] mm, [1, 0.5] mm)`. A number that already
 * carries a unit stays; in a list that mixes the two, each bare number takes `mm`.
 */
export function boardUnitsRule(text, dialect) {
  const t = tokenize(text);
  const sig = (i) => nextSignificant(t, i);
  // Token ranges [open, close] of the statements the rule applies to.
  const ranges = [];
  if (dialect === 'circuit.layout') {
    ranges.push([0, t.length - 1]);
  } else {
    for (let i = 0; i < t.length; i++) {
      if (t[i].kind !== 'ident' || !['footprint', 'symbol'].includes(t[i].text)) continue;
      const prev = prevSignificant(t, i - 1);
      if (prev >= 0 && !(t[prev].kind === 'punct' && ['{', '}'].includes(t[prev].text)) && t[prev].kind !== 'ident' && t[prev].kind !== 'string' && t[prev].kind !== 'number') continue;
      // `footprint <name> = { … }` (a declaration, not a `footprint = …` field).
      const name = sig(i + 1);
      if (!t[name] || !['ident', 'string'].includes(t[name].kind)) continue;
      const eq = sig(name + 1);
      if (!(t[eq]?.kind === 'punct' && t[eq].text === '=')) continue;
      const open = sig(eq + 1);
      if (!(t[open]?.kind === 'punct' && t[open].text === '{')) continue;
      const close = closing(t, open);
      if (close > 0) ranges.push([open, close]);
    }
  }
  if (!ranges.length) return text;
  const inRange = (i) => ranges.some(([a, b]) => i >= a && i <= b);
  const after = new Map(); // token index → text inserted after it
  const isUnit = (i) => t[i]?.kind === 'ident' && /^[\p{L}°µ]/u.test(t[i].text);
  /** The token after `i` on its line, past spaces. */
  const following = (i) => {
    let j = i + 1;
    while (t[j]?.kind === 'ws') j++;
    return j;
  };
  /** A number (with its sign) starting at `i`: the index of its last token, or -1. */
  const numberAt = (i) => {
    if (t[i]?.kind === 'punct' && t[i].text === '-') i = sig(i + 1);
    return t[i]?.kind === 'number' ? i : -1;
  };
  /** Whether the value at `i` holds only numbers and lists with no unit; its end, or -1. */
  const bareList = (open) => {
    const close = closing(t, open);
    if (close < 0) return { close: -1, bare: false, mixed: false };
    let bare = true;
    let mixed = false;
    for (let j = open + 1; j < close; j++) {
      if (isTrivia(t[j])) continue;
      if (t[j].kind === 'ident') { bare = false; mixed = true; continue; }
      if (t[j].kind === 'number' || (t[j].kind === 'punct' && '[],-'.includes(t[j].text))) continue;
      return { close, bare: false, mixed: false, other: true };
    }
    return { close, bare, mixed };
  };
  /** Adds `unit` to the value starting at `i`. */
  const unitValue = (i, unit) => {
    const end = numberAt(i);
    if (end >= 0) {
      if (!isUnit(following(end))) after.set(end, ` ${unit}`);
      return;
    }
    if (t[i]?.kind === 'punct' && t[i].text === '[') {
      const list = bareList(i);
      if (list.close < 0 || list.other) return;
      if (isUnit(following(list.close))) return;
      if (list.bare) {
        after.set(list.close, ` ${unit}`);
        return;
      }
      // Mixed: each bare number takes the unit.
      for (let j = i + 1; j < list.close; j++) {
        if (t[j].kind !== 'number') continue;
        if (!isUnit(following(j))) after.set(j, ` ${unit}`);
      }
    }
  };
  for (let i = 0; i < t.length; i++) {
    if (t[i].kind !== 'ident' || !inRange(i)) continue;
    const next = sig(i + 1);
    if (t[next]?.kind === 'punct' && t[next].text === '=') {
      // A key, not a statement word (`track GND = …`): the token before is `{`, `(`, `,` or a line start.
      const prev = prevSignificant(t, i - 1);
      const keyed = prev < 0 || (t[prev].kind === 'punct' && ['{', '(', ','].includes(t[prev].text)) || t.slice(prev + 1, i).some((x) => x.kind === 'nl');
      if (!keyed) continue;
      const value = sig(next + 1);
      if (BOARD_LENGTH_KEYS.has(t[i].text)) unitValue(value, 'mm');
      else if (BOARD_ANGLE_KEYS.has(t[i].text)) unitValue(value, 'deg');
    } else if (BOARD_GRAPHIC_CALLS.has(t[i].text) && t[next]?.kind === 'punct' && t[next].text === '(') {
      const close = closing(t, next);
      if (close < 0) continue;
      // Positional arguments: the items at depth one that are not `name = value`.
      let j = sig(next + 1);
      while (j < close) {
        const k = sig(j + 1);
        const named = t[j].kind === 'ident' && t[k]?.kind === 'punct' && t[k].text === '=';
        if (!named) unitValue(j, 'mm');
        // Skip to the next comma at depth one.
        let depth = 0;
        while (j < close) {
          const x = t[j];
          if (x.kind === 'punct' && x.text in OPEN) depth++;
          else if (x.kind === 'punct' && [']', ')', '}'].includes(x.text)) depth--;
          else if (depth === 0 && x.kind === 'punct' && x.text === ',') break;
          j++;
        }
        j = sig(j + 1);
      }
    }
  }
  if (!after.size) return text;
  let out = '';
  for (let i = 0; i < t.length; i++) {
    out += t[i].text;
    if (after.has(i)) out += after.get(i);
  }
  return out;
}

/**
 * Rule `sheet_units`: in a drawing, `at = [100, 80]` becomes `at = [100, 80] mm` and
 * `scale = [1, 2]` becomes `scale = 1/2`. A position that already carries a unit stays.
 */
export function sheetUnitsRule(text) {
  const num = '-?[0-9]+(?:\\.[0-9]*)?';
  const at = new RegExp(`\\bat = \\[\\s*(${num})\\s*,\\s*(${num})\\s*\\](?![ \\t]*[A-Za-z])`, 'g');
  const scale = /\bscale = \[\s*([0-9]+)\s*,\s*([0-9]+)\s*\]/g;
  return text
    .replace(at, (_, x, y) => `at = [${x}, ${y}] mm`)
    .replace(scale, (_, a, b) => `scale = ${a}/${b}`);
}

/**
 * Rule `sheets`: a drawing sheet is a scope holding its views and tables. `sheet "1" = {
 * format = a3, scale = [1, 2] }` and the views and tables that say `sheet = "1"` become `sheet
 * s1 { format = a3  scale = [1, 2]  view front = …  table bom = … }`, without the `sheet`
 * arguments.
 */
export function sheetsRule(text) {
  if (!/^[ \t]*sheet\s+("[^"\n]*"|[A-Za-z_][A-Za-z0-9_]*)\s*=\s*\{/m.test(text)) return text;
  const tokens = tokenize(text);
  const d = tokens.findIndex((t, i) => t.kind === 'ident' && t.text === 'drawing' && (i === 0 || tokens[i - 1].kind === 'nl'));
  if (d < 0) return text;
  const open = tokens.findIndex((t, i) => i > d && t.kind === 'punct' && t.text === '{');
  const close = closing(tokens, open);
  if (open < 0 || close < 0) return text;
  const items = splitItems(tokens, open, close, true);
  const lineStart = (offset) => text.lastIndexOf('\n', offset - 1) + 1;
  const lineEnd = (offset) => {
    const nl = text.indexOf('\n', offset);
    return nl < 0 ? text.length : nl + 1;
  };
  // Each statement's region: from after the previous statement's line (its leading comments)
  // to the end of its own last line.
  let previousEnd = lineEnd(tokens[open].end);
  const statements = items.map((item) => {
    const first = tokens[item.start];
    const last = tokens[item.end - 1];
    const region = { start: previousEnd, end: lineEnd(last.end), first: item.start, last: item.end - 1 };
    previousEnd = region.end;
    return region;
  });
  const words = (st) => {
    const word = tokens[st.first].text;
    const nameAt = nextSignificant(tokens, st.first + 1);
    return { word, name: tokens[nameAt]?.text ?? '', nameAt };
  };
  const indent = statements.length ? lineIndent(tokens, statements[0].first) : '    ';
  const inner = `${indent}    `;
  const reindent = (body) => body.split('\n').map((line) => (line.trim() ? `    ${line}` : line)).join('\n');
  const sheets = new Map();
  const children = new Map();
  const moved = new Set();
  for (const [index, st] of statements.entries()) {
    const { word, name, nameAt } = words(st);
    if (word === 'sheet') {
      const eq = nextSignificant(tokens, nameAt + 1);
      const brace = nextSignificant(tokens, eq + 1);
      if (tokens[eq]?.text !== '=' || tokens[brace]?.text !== '{') continue;
      const end = closing(tokens, brace);
      const fields = splitItems(tokens, brace, end, true).map((f) => text.slice(tokens[f.start].start, tokens[f.end - 1].end));
      const lead = text.slice(st.start, lineStart(tokens[st.first].start)).replace(/^[ \t]*\n/gm, '');
      sheets.set(index, { name: sheetName(name), old: name.startsWith('"') ? JSON.parse(name) : name, fields, lead });
    } else if (word === 'view' || word === 'table') {
      const call = tokens.findIndex((t, i) => i > nameAt && i <= st.last && t.kind === 'punct' && t.text === '(');
      if (call < 0) continue;
      const end = closing(tokens, call);
      const args = splitItems(tokens, call, end, false);
      const at = args.findIndex((a) => tokens[a.start].text === 'sheet' && tokens[nextSignificant(tokens, a.start + 1)]?.text === '=');
      if (at < 0) continue;
      const arg = args[at];
      const valueTok = tokens[nextSignificant(tokens, nextSignificant(tokens, arg.start + 1) + 1)];
      const sheet = valueTok.kind === 'string' ? JSON.parse(valueTok.text) : valueTok.text;
      const multiline = text.slice(tokens[call].end, tokens[args[0].start].start).includes('\n');
      let cut;
      const comma = nextSignificant(tokens, arg.end);
      if (multiline) {
        const stop = tokens[comma]?.text === ',' ? tokens[comma].end : tokens[arg.end - 1].end;
        cut = [lineStart(tokens[arg.start].start), lineEnd(stop)];
      } else if (tokens[comma]?.text === ',') {
        cut = [tokens[arg.start].start, tokens[nextSignificant(tokens, comma + 1)].start];
      } else {
        const before = prevSignificant(tokens, arg.start - 1);
        cut = [tokens[before].text === ',' ? tokens[before].start : tokens[arg.start].start, tokens[arg.end - 1].end];
      }
      const body = text.slice(st.start, cut[0]) + text.slice(cut[1], st.end);
      const leadingBlank = body.replace(/^([ \t]*\n)+/, '');
      if (!children.has(sheet)) children.set(sheet, { view: [], table: [] });
      children.get(sheet)[word].push(reindent(leadingBlank.replace(/\n$/, '')));
      moved.add(index);
    }
  }
  if (!sheets.size) return text;
  let out = text.slice(0, statements[0]?.start ?? close);
  for (const [index, st] of statements.entries()) {
    if (moved.has(index)) continue;
    const sheet = sheets.get(index);
    if (!sheet) {
      out += text.slice(st.start, st.end);
      continue;
    }
    const kids = children.get(sheet.old) ?? { view: [], table: [] };
    const groups = [sheet.fields.map((f) => `${inner}${f}`).join('\n'), kids.view.join('\n'), kids.table.join('\n')].filter((g) => g.trim());
    out += `\n${sheet.lead}${indent}sheet ${sheet.name} {\n${groups.join('\n\n')}\n${indent}}\n\n`;
  }
  out += text.slice(statements.length ? statements[statements.length - 1].end : tokens[close].start);
  return out.replace(/\n{3,}/g, '\n\n').replace(/\{\n\n/g, '{\n').replace(/\n\n(\s*\})/g, '\n$1');
}

/** The names a library `.circuit` declares: part MPNs, footprints and symbols. */
function libraryNames(text) {
  const names = [];
  const re = /^(?:part|footprint|symbol)\s+("(?:[^"\\]|\\.)*"|[A-Za-z_][A-Za-z0-9_]*)\s*=/gm;
  for (let m; (m = re.exec(text)); ) names.push(m[1].startsWith('"') ? JSON.parse(m[1]) : m[1]);
  return names;
}

/** `name` as an import list writes it: quoted when it is not an identifier. */
const importName = (name) => (/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) ? name : JSON.stringify(name));

/**
 * Rule `circuit_imports`: a circuit's or board's `use` lines become imports. `use circuit io`
 * becomes `import { io } from "./io.circuit"` (the file in the folder that declares it); `use
 * sheet buck from "./power" as reg` becomes `import { buck as reg } from "./power"`; `use
 * "lib/parts.circuit"` becomes an import of the library entries the file names (`import {
 * "LDO-3V3", sot23 } from "lib/parts.circuit"`); `use "lib/conn" as conn` and `use library
 * passives from "lib/passives"` become `import * as …`.
 */
export function circuitImportsRule(text, file, folders = fileFolders) {
  const here = file ? path.dirname(file) : null;
  const NAME = '[A-Za-z_][A-Za-z0-9_]*';
  const SRC = '("[^"]*"|[A-Za-z_][A-Za-z0-9_.]*)';
  const named = new RegExp(`^use (circuit|sheet|interface|net_class) (${NAME})(?: from ${SRC})?(?: @ ("[^"]*"))?(?: as (${NAME}))?\\s*$`);
  const library = new RegExp(`^use library (${NAME}) from ${SRC}(?: @ ("[^"]*"))?(?: as (${NAME}))?\\s*$`);
  const folder = new RegExp(`^use ("[^"]*")(?: @ ("[^"]*"))?(?: as (${NAME}))?\\s*$`);
  const pinText = (pin) => (pin ? ` @ ${pin}` : '');
  const srcText = (src) => (src.startsWith('"') ? JSON.parse(src) : `./+${src.split('.').join('/+')}`);
  let changed = false;
  const lines = text.split('\n').map((line) => {
    let m = named.exec(line);
    if (m) {
      const [, kind, name, src, pin, alias] = m;
      let from;
      if (kind === 'circuit') {
        from = importPath(folders, here, 'circuit', name, src);
        if (from === '.') from = `./${name}.circuit`;
      } else {
        from = src === undefined ? '.' : srcText(src);
      }
      changed = true;
      const spec = alias && alias !== name ? `${name} as ${alias}` : name;
      return `import { ${spec} } from ${JSON.stringify(from)}${pinText(pin)}`;
    }
    m = library.exec(line);
    if (m) {
      const [, name, src, pin, alias] = m;
      changed = true;
      return `import * as ${alias ?? name} from ${JSON.stringify(srcText(src))}${pinText(pin)}`;
    }
    m = folder.exec(line);
    if (!m) return line;
    const [, src, pin, alias] = m;
    const from = JSON.parse(src);
    if (!from.endsWith('.circuit')) {
      changed = true;
      return `import * as ${alias ?? 'lib'} from ${src}${pinText(pin)}`;
    }
    // A library file: import the entries this file names.
    const listed = here === null ? [] : folders.list(path.dirname(path.join(here, from)));
    const moduleName = path.basename(from).replace(/\.circuit$/, '.module');
    const libText = (listed.find(([f]) => f === path.basename(from)) ?? listed.find(([f]) => f === moduleName) ?? [])[1];
    if (!libText) return line;
    const used = new Set();
    for (const t of text.matchAll(/"((?:[^"\\]|\\.)*)"|([A-Za-z_][A-Za-z0-9_]*)/g)) used.add(t[1] ?? t[2]);
    const names = libraryNames(libText).filter((n) => used.has(n));
    if (!names.length) return line;
    changed = true;
    return `import { ${names.map(importName).join(', ')} } from ${src}${pinText(pin)}`;
  });
  return changed ? lines.join('\n') : text;
}

export function dialectOf(file) {
  const name = path.basename(file);
  if (name.endsWith('.circuit.layout')) return 'circuit.layout';
  const ext = name.split('.').pop();
  return DIALECTS.includes(ext) ? ext : null;
}

// ---------------------------------------------------------------------------------------
// Embedded sources: Markdown fences, Rust and TypeScript string literals

const FENCE_DIALECTS = { part: 'part', assembly: 'assembly', drawing: 'drawing', circuit: 'circuit', 'circuit.layout': 'circuit.layout', layout: 'circuit.layout', module: 'module' };

/** The dialect of a design source by its first declaration, or null. */
export function sniffDialect(text) {
  const body = text.replace(/^\s*(runmat\s+\S+\s*\n|std\s+\S+\s*\n)*/, '');
  const m = /^(?:\s*(?:\/\/[^\n]*|use\s[^\n]*|import\s[^\n]*))*\s*(part|assembly|drawing|circuit|layout)\s+("[^"]*"|[A-Za-z_][A-Za-z0-9_]*)\s*\{/.exec(body);
  if (!m) return null;
  return m[1] === 'layout' ? 'circuit.layout' : m[1];
}

export function convertMarkdown(text) {
  return onlyRule ? convertFences(text) : convertInlineCode(convertFences(text));
}

/** Inline code in prose: the renamed statement words. */
function convertInlineCode(text) {
  return text.split(/(```[\s\S]*?```)/).map((part, index) => (index % 2 ? part : part
    .replace(/`publish( [^`]*)?`/g, (m, rest) => `\`export${rest ?? ''}\``)
    .replace(/`at_least_one`/g, '`one_or_more`')
    .replace(/`view ([a-z_<>]+) = \{ from/g, '`camera $1 = { from'))).join('');
}

function convertFences(text) {
  return text.replace(/(^|\n)([ \t]*)```([A-Za-z.]*)([^\n]*)\n([\s\S]*?)\n\2```/g, (all, lead, indent, lang, rest, body) => {
    const dialect = FENCE_DIALECTS[lang] ?? (['text', 'txt', 'runmat', ''].includes(lang) ? sniffDialect(body) : null);
    if (!dialect) return all;
    const unindented = body.split('\n').map((line) => (line.startsWith(indent) ? line.slice(indent.length) : line)).join('\n');
    const converted = convertDesignSource(unindented, dialect).text;
    const reindented = converted.split('\n').map((line) => (line ? indent + line : line)).join('\n');
    return `${lead}${indent}\`\`\`${lang}${rest}\n${reindented}\n${indent}\`\`\``;
  });
}

function unescapeRust(body) {
  return body.replace(/\\(["\\nrt'0])/g, (m, c) => ({ n: '\n', r: '\r', t: '\t', 0: '\0' }[c] ?? c));
}

function escapeRust(text) {
  return text.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\t/g, '\\t');
}

const HEADER_ONLY = /^runmat 0\.7\n(?:std 1\n)?\n?/;

/**
 * One Rust literal's text, converted, or null when it holds no design source. A format
 * string (`{{`, `{name}`) is converted with its placeholders standing in as identifiers and
 * its braces escaped again after; a literal that is only a header loses the header.
 */
function convertRustLiteral(plain) {
  const isFormat = /\{\{|\}\}/.test(plain);
  let marks = plain;
  const holes = [];
  if (isFormat) {
    marks = plain.replace(/\{\{|\}\}|\{[A-Za-z_][\w.]*(?::[^{}]*)?\}|\{\}/g, (m) => {
      if (m === '{{') return '{';
      if (m === '}}') return '}';
      holes.push(m);
      return `__FMT${holes.length - 1}__`;
    });
  }
  const dialect = sniffDialect(marks);
  let converted;
  if (dialect) converted = convertDesignSource(marks, dialect).text;
  else if (!onlyRule && HEADER_ONLY.test(marks) && marks.replace(HEADER_ONLY, '').trim() !== '') converted = marks.replace(HEADER_ONLY, '');
  else return null;
  if (!isFormat) return converted;
  return converted
    .replace(/[{}]/g, (b) => b + b)
    .replace(/__FMT(\d+)__/g, (m, n) => holes[Number(n)]);
}

/** Rust string literals holding a design source (by its header or declaration). */
export function convertRust(text, report) {
  // Raw strings: r"…", r#"…"#, r##"…"##.
  let out = text.replace(/r(#*)"([\s\S]*?)"\1/g, (all, hashes, body) => {
    const dialect = sniffDialect(body);
    if (!dialect) return all;
    const converted = convertDesignSource(body, dialect).text;
    return `r${hashes}"${converted}"${hashes}`;
  });
  // Plain strings without line continuations or format braces.
  out = out.replace(/(^|[^r#\w])"((?:[^"\\]|\\[\s\S])*)"/g, (all, lead, body) => {
    if (/\\\n/.test(body)) {
      if (report && /runmat 0\.7/.test(body)) report.push('continued string');
      return all;
    }
    const plain = unescapeRust(body);
    const converted = convertRustLiteral(plain);
    if (converted === null || converted === plain) return all;
    // Keep the literal's line style: `\n` escapes stay escapes.
    const escaped = escapeRust(converted);
    return `${lead}"${body.includes('\n') ? escaped : escaped.replace(/\n/g, '\\n')}"`;
  });
  return out;
}

/** TypeScript template and quoted literals holding a design source. */
export function convertTypeScript(text) {
  return convertTemplates(convertQuoted(text));
}

function convertQuoted(text) {
  return text.replace(/(^|[^\\\w])(["'])((?:(?!\2)[^\\\n]|\\.)*)\2/g, (all, lead, quoteMark, body) => {
    const plain = unescapeRust(body);
    const dialect = sniffDialect(plain);
    if (!dialect) return all;
    const converted = convertDesignSource(plain, dialect).text;
    if (converted === plain) return all;
    const escaped = converted.replace(/\\/g, '\\\\').replace(new RegExp(quoteMark, 'g'), `\\${quoteMark}`)
      .replace(/\t/g, '\\t').replace(/\n/g, '\\n').replace(/\r/g, '\\r');
    return `${lead}${quoteMark}${escaped}${quoteMark}`;
  });
}

function convertTemplates(text) {
  return text.replace(/`((?:[^`\\]|\\[\s\S])*)`/g, (all, body) => {
    if (body.includes('${')) {
      // Convert the static text around placeholders.
      const dialect = sniffDialect(body.replace(/\$\{[^}]*\}/g, 'x'));
      if (!dialect) return all;
      const parts = body.split(/(\$\{[^}]*\})/);
      const marks = parts.map((part, index) => (index % 2 ? `__PH${index}__` : part)).join('');
      const converted = convertDesignSource(marks, dialect).text;
      return '`' + converted.replace(/__PH(\d+)__/g, (m, n) => parts[Number(n)]) + '`';
    }
    const dialect = sniffDialect(body);
    if (!dialect) return all;
    return '`' + convertDesignSource(body, dialect).text + '`';
  });
}

export function convertFile(file, text, report) {
  const dialect = dialectOf(file);
  if (dialect) return convertDesignSource(text, dialect, file).text;
  if (/\.(md|mdx)$/.test(file)) return convertMarkdown(text);
  if (/\.rs$/.test(file)) return convertRust(text, report);
  if (/\.(ts|tsx|mjs|js)$/.test(file)) return convertTypeScript(text);
  return text;
}

/** Whether a `.fea` source holds only `material` declarations (and imports): a material
 * library that rule `materials` turns into a `.module`. */
export function isMaterialLibrary(text) {
  let depth = 0;
  let materials = 0;
  for (const raw of text.split('\n')) {
    const line = raw.replace(/\/\/.*$/, '').trim();
    if (depth === 0 && line) {
      if (/^material\s+[A-Za-z_][A-Za-z0-9_]*\s*\{/.test(line)) materials++;
      else if (!/^import\b/.test(line) && line !== '}') return false;
    }
    for (const c of line) {
      if (c === '{') depth++;
      else if (c === '}') depth--;
    }
  }
  return materials > 0;
}

/** Rule `materials`: a `.fea` material library's text as a `.module`: each `material x {` and
 * each group `thermal {` opens a record with `=`. */
export function materialsRule(text) {
  if (!isMaterialLibrary(text)) return text;
  return text
    .split('\n')
    .map((line) => line.replace(/^(\s*)(material\s+[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_]*)\s*\{\s*$/, '$1$2 = {'))
    .join('\n')
    .replace(/(from\s+")([^"]+)\.fea"/g, '$1$2.module"');
}

/** Rule `materials` for importers: `from "x.fea"` names `x.module` when `x.fea` is (or was) a
 * material library among `libraries` (absolute paths without extension). */
export function materialImportsRule(text, file, libraries) {
  return text.replace(/(from\s+")([^"]+)\.fea"/g, (whole, head, stem) => {
    const target = path.resolve(path.dirname(file), stem);
    return libraries.has(target) ? `${head}${stem}.module"` : whole;
  });
}

// ---------------------------------------------------------------------------------------
// Rule `material_table`: the 0.7.2 material name table, kept here only to write each project's
// declarations with the densities the table gave (kg/m^3). The first entry with a key in the
// name wins: a key with an underscore anywhere in the name, any other key as a whole word.

export const TABLE_DENSITIES = [
  [['7075', 'al_7075'], 2810],
  [['2024', 'al_2024'], 2780],
  [['6061', 'al_6061', '6063'], 2700],
  [['aluminum', 'aluminium'], 2700],
  [['ti_6al_4v', 'ti6al4v'], 4430],
  [['titanium'], 4500],
  [['stainless', '304', '316', '17_4'], 7950],
  [['inconel'], 8190],
  [['steel', 'iron', 's235', 's275', 's355', 'a36'], 7850],
  [['nickel'], 8900],
  [['copper', 'c110', 'c101'], 8940],
  [['brass'], 8500],
  [['bronze'], 8800],
  [['gold'], 19300],
  [['magnesium', 'az31'], 1770],
  [['carbon_fiber', 'carbon_fibre', 'cfrp', 'prepreg', 'carbon'], 1600],
  [['batt', 'mineral_wool', 'glass_wool', 'rock_wool'], 20],
  [['xps', 'extruded_polystyrene'], 35],
  [['eps', 'expanded_polystyrene', 'polystyrene', 'foam_board'], 20],
  [['concrete', 'grout'], 2400],
  [['gravel', 'crushed_stone', 'aggregate'], 1600],
  [['stucco', 'cement_plaster', 'mortar'], 1860],
  [['gypsum', 'drywall'], 700],
  [['asphalt', 'shingle'], 1100],
  [['osb', 'oriented_strand'], 620],
  [['lvl', 'lsl', 'glulam', 'engineered_lumber'], 600],
  [['douglas_fir', 'hem_fir', 'spf', 'lumber'], 530],
  [['fiberglass', 'fibreglass', 'gfrp', 'composite'], 1850],
  [['fr4', 'fr_4', 'board'], 1850],
  [['glass_filled_nylon', 'pa6_gf30', 'pa66_gf30', 'nylon_gf', 'glass_filled'], 1360],
  [['glass', 'glazing'], 2500],
  [['acrylic', 'pmma'], 1180],
  [['polycarbonate'], 1200],
  [['abs'], 1050],
  [['nylon', 'pa6', 'pa12'], 1140],
  [['pom', 'acetal', 'delrin'], 1410],
  [['peek'], 1320],
  [['pla'], 1240],
  [['petg'], 1270],
  [['polypropylene'], 905],
  [['hdpe', 'polyethylene'], 950],
  [['pvc'], 1380],
  [['epoxy', 'mold_compound', 'mould_compound'], 1850],
  [['silicone', 'gap_pad'], 2400],
  [['rubber', 'elastomer', 'neoprene', 'epdm', 'nitrile'], 1200],
  [['wood', 'pine'], 500],
  [['oak'], 750],
  [['plywood', 'birch'], 650],
];

/** The density the 0.7.2 table gave `material` (with or without `material.`), or null. */
export function tableDensity(material) {
  const name = material.replace(/^material\./, '').toLowerCase();
  const words = name.split(/[^\p{L}\p{N}]+/u).filter(Boolean);
  for (const [keys, density] of TABLE_DENSITIES) {
    if (keys.some((k) => (k.includes('_') ? name.includes(k) : words.includes(k)))) return density;
  }
  return null;
}

/** The display colors the 0.7.2 table gave by family words, in match order: the first family
 * with a word in the name wins (a word with `_` anywhere in the name, any other a whole word). */
export const TABLE_COLORS = [
  [["glass_filled", "glass_fibre_filled", "glass_fiber_filled", "nylon_gf", "pa6_gf", "pa66_gf", "gf30"], "#e6e6e0"],
  [["glass", "glazing", "acrylic", "pmma", "polycarbonate_clear", "clear", "sapphire", "quartz"], "#8cadc759"],
  [["rubber", "elastomer", "silicone", "neoprene", "epdm", "nitrile", "viton", "tyre", "tire", "urethane_rubber"], "#242426"],
  [["copper", "c110", "c101"], "#c7805c"],
  [["brass", "bronze"], "#ccad66"],
  [["gold", "enig"], "#dbb861"],
  [["titanium", "ti_6al_4v", "ti6al4v"], "#99999e"],
  [["steel", "stainless", "inconel", "iron", "nickel", "s235", "s355"], "#9ea3ab"],
  [["aluminum", "aluminium", "al_6061", "al_7075", "al_2024"], "#c7ccd4"],
  [["batt", "mineral_wool", "glass_wool", "rock_wool"], "#edcc80"],
  [["xps", "eps", "polystyrene", "extruded_polystyrene", "expanded_polystyrene", "foam_board"], "#94c2e0"],
  [["concrete", "grout", "mortar"], "#a8a8a3"],
  [["gravel", "crushed_stone", "aggregate"], "#858078"],
  [["stucco", "cement_plaster", "gypsum", "drywall"], "#e6e0d1"],
  [["asphalt", "shingle"], "#4c4c52"],
  [["osb", "oriented_strand"], "#cca86b"],
  [["carbon_fiber", "carbon_fibre", "cfrp"], "#383b40"],
  [["composite", "gfrp", "fiberglass", "fibreglass", "laminate"], "#e0e3e6"],
  [["epoxy", "mold_compound", "mould_compound"], "#29292b"],
  [["fr4", "fr_4"], "#4c6b3d"],
  [["plastic", "abs", "nylon", "pom", "acetal", "delrin", "pla", "petg", "polypropylene", "polyethylene", "hdpe", "peek", "pvc", "polycarbonate"], "#e6e6e0"],
  [["wood", "oak", "pine", "plywood", "birch", "lumber", "douglas_fir", "hem_fir", "spf", "lvl", "lsl", "glulam"], "#b88f61"],
];

/** The section linings the 0.7.2 table gave by name words, in match order. */
export const TABLE_LININGS = [
  [["batt", "loose_fill", "glass_wool", "mineral_wool", "rock_wool", "cellulose"], "insulation"],
  [["xps", "eps", "polystyrene", "polyiso", "foam_board"], "rigid_insulation"],
  [["gypsum", "drywall", "stucco", "plaster", "cement_plaster"], "gypsum"],
  [["concrete", "grout", "mortar"], "concrete"],
  [["earth", "soil", "gravel", "crushed_stone", "aggregate", "backfill"], "earth"],
  [["lumber", "wood", "douglas_fir", "hem_fir", "spf", "pine", "oak", "birch", "plywood", "osb", "oriented_strand", "lvl", "lsl", "glulam", "i_joist", "timber"], "wood"],
  [["steel", "stainless", "iron", "rebar", "s235", "s275", "s355", "a36"], "steel"],
];

/** The display color the 0.7.2 table gave `material`, as sRGB hex, or null. */
export function tableColor(material) {
  const name = material
    .replace(/^material\./, '')
    .toLowerCase()
    .split(/[\s-]+/)
    .filter(Boolean)
    .join('_');
  const tokens = name.split('_');
  for (const [words, color] of TABLE_COLORS) {
    if (words.some((w) => (w.includes('_') ? name.includes(w) : tokens.includes(w)))) return color;
  }
  return null;
}

/** The section lining the 0.7.2 table gave `material`, or null for `general`. */
export function tableLining(material) {
  const name = material.replace(/^material\./, '').toLowerCase();
  const words = name.split(/[^\p{L}\p{N}]+/u).filter(Boolean);
  for (const [keys, lining] of TABLE_LININGS) {
    if (keys.some((k) => (k.includes('_') ? name.includes(k) : words.includes(k)))) return lining;
  }
  return null;
}

/** The names a design file's imports bring in, with the source each comes from. */
function importedNames(text) {
  const out = new Map();
  const re = /^[ \t]*import\s*\{([^}]*)\}\s*from\s*"([^"]+)"/gm;
  let m;
  while ((m = re.exec(text))) {
    for (const item of m[1].split(',')) {
      const parts = item.trim().split(/\s+as\s+/);
      const local = (parts[1] ?? parts[0]).trim();
      if (local) out.set(local.replace(/^"|"$/g, ''), m[2]);
    }
  }
  return out;
}

/** The materials a part or assembly names (without `material.`), comments left out. */
export function materialNames(text) {
  const names = new Set();
  const code = text.replace(/\/\/[^\n]*/g, '');
  const field = /\bmaterial\s*=\s*(?:"(?:material\.)?([A-Za-z0-9_]+)"|(?:material\.)?([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_.]))/g;
  let m;
  while ((m = field.exec(code))) names.add(m[1] ?? m[2]);
  const assign = /\bassign\s+material\.([A-Za-z_][A-Za-z0-9_]*)/g;
  while ((m = assign.exec(code))) names.add(m[1]);
  return names;
}

/** The materials a `.module` declares. */
export function declaredMaterials(text) {
  const out = new Map();
  const re = /^[ \t]*(?:export\s+|private\s+)?material\s+([A-Za-z_][A-Za-z0-9_]*)\b/gm;
  let m;
  while ((m = re.exec(text))) out.set(m[1], m.index);
  return out;
}

/** The declaration rule `material_table` writes for `name`; a material that was written as a
 * label (`"Aluminum 6061"`) keeps the label as its `///` comment and the label's density. */
export function tableDeclaration(name, label = null) {
  const looked = label ?? name;
  const density = tableDensity(looked);
  const color = tableColor(looked);
  const lining = tableLining(looked);
  const doc = label ? `/// ${label}\n` : '';
  const fields = [];
  if (density !== null) fields.push(`mass_density = ${density} kg/m^3`);
  if (color !== null) fields.push(`color = "${color}"`);
  if (lining !== null) fields.push(`section_lining = ${lining}`);
  if (fields.length === 0) return `${doc}material ${name} = {}\n`;
  // The canonical form: one line when it fits in 100 columns, else one field a line.
  const line = `material ${name} = { ${fields.join(', ')} }`;
  return line.length <= 100
    ? `${doc}${line}\n`
    : `${doc}material ${name} = {\n    ${fields.join('\n    ')}\n}\n`;
}

/** The name rule `material_table` gives a material written as a label: lower case, each run of
 * other characters an underscore (`"Aluminum 6061-T6"` → `aluminum_6061_t6`). */
export function labelName(label) {
  return label.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
}

/** `text` with each material written as a label (`material = "Aluminum 6061"`, a string that is
 * no name) written as a name (`material = material.aluminum_6061`), and the labels by name. */
export function labelsToNames(text) {
  const labels = new Map();
  const out = text.replace(/\bmaterial(\s*=\s*)"([^"\n]*[^A-Za-z0-9_."\n][^"\n]*)"/g, (whole, eq, label) => {
    const name = labelName(label);
    if (!name) return whole;
    labels.set(name, label);
    return `material${eq}material.${name}`;
  });
  return { text: out, labels };
}

/** `text` with `name` imported from `from`: added to an import from it, or on a new line above
 * the first line that is not a comment, a blank or an import. */
export function addMaterialImport(text, names, from) {
  if (!names.length) return text;
  const lines = text.split('\n');
  const quoted = `from "${from}"`;
  const at = lines.findIndex((l) => /^\s*import\s*\{/.test(l) && l.trim().endsWith(quoted));
  if (at >= 0) {
    const have = [...importedNames(lines[at]).keys()];
    const all = [...have, ...names.filter((n) => !have.includes(n))];
    lines[at] = lines[at].replace(/\{[^}]*\}/, `{ ${all.join(', ')} }`);
    return lines.join('\n');
  }
  const lastImport = lines.findLastIndex((l) => /^import\b/.test(l.trim()));
  const firstCode = lines.findIndex((l) => {
    const t = l.trim();
    return t && !t.startsWith('//') && !t.startsWith('import');
  });
  if (lastImport >= 0 && (firstCode < 0 || lastImport < firstCode)) {
    lines.splice(lastImport + 1, 0, `import { ${names.join(', ')} } ${quoted}`);
    return lines.join('\n');
  }
  let insert = firstCode;
  if (insert < 0) insert = 0;
  // Keep a file's header comment above the imports, and the imports together.
  lines.splice(insert, 0, `import { ${names.join(', ')} } ${quoted}`);
  const after = lines[insert + 1] ?? '';
  const before = lines[insert - 1];
  if (after.trim() && !after.trim().startsWith('import')) lines.splice(insert + 1, 0, '');
  if (before !== undefined && before.trim().startsWith('//') && !before.trim().startsWith('///')) lines.splice(insert, 0, '');
  return lines.join('\n');
}

/** Whether an import source names something on disk, from the file at `file`. */
function sourceExists(file, from) {
  if (!from.startsWith('.') && !from.startsWith('/')) return true; // a package
  const target = path.resolve(path.dirname(file), from);
  return ['', '.module', '.part', '.assembly', '.circuit'].some((ext) => fs.existsSync(target + ext));
}

/**
 * Rule `material_table` for one project folder: writes `<root>/materials.module` with the
 * materials the project's parts and assemblies name, and imports them. Returns the files it
 * changed, and the names whose existing declaration gives a different density than the table.
 */
export function materialTableProject(root, files, check = false) {
  const design = files.filter((f) => /\.(part|assembly)$/.test(f) && f.startsWith(root + path.sep));
  const module = path.join(root, 'materials.module');
  const moduleText = fs.existsSync(module) ? fs.readFileSync(module, 'utf8') : '';
  const declared = declaredMaterials(moduleText);
  const wanted = new Set();
  const labels = new Map();
  const edits = new Map();
  for (const file of design) {
    const original = fs.readFileSync(file, 'utf8');
    const named = labelsToNames(original);
    let text = named.text;
    for (const [name, label] of named.labels) labels.set(name, label);
    if (text !== original) edits.set(file, text);
    const imported = importedNames(text);
    const from = path.relative(path.dirname(file), module).split(path.sep).join('/');
    const spec = from.startsWith('.') ? from : `./${from}`;
    const names = [];
    for (const name of materialNames(text)) {
      const source = imported.get(name);
      if (source !== undefined && sourceExists(file, source)) continue;
      if (source !== undefined) {
        // An import from nothing: drop the name from that import.
        text = text.replace(new RegExp(`^([ \\t]*import\\s*\\{)([^}]*)(\\}\\s*from\\s*"${source.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}"[^\\n]*)\\n?`, 'm'), (whole, head, list, tail) => {
          const rest = list.split(',').map((x) => x.trim()).filter((x) => x && x !== name && !x.endsWith(` as ${name}`));
          return rest.length ? `${head} ${rest.join(', ')} ${tail}\n` : '';
        });
      }
      names.push(name);
      wanted.add(name);
    }
    if (names.length) edits.set(file, addMaterialImport(text, names.sort(), spec).replace(/^\n+/, ''));
  }
  const fresh = [...wanted].filter((n) => !declared.has(n)).sort();
  const changed = [];
  if (fresh.length) {
    const parts = fresh.map((n) => tableDeclaration(n, labels.get(n) ?? null));
    const head = moduleText ? moduleText.replace(/\n*$/, '\n\n') : '';
    const next = head + parts.join('\n');
    if (!check) fs.writeFileSync(module, next);
    changed.push(module);
  }
  for (const [file, text] of edits) {
    if (!check) fs.writeFileSync(file, text);
    changed.push(file);
  }
  const differ = [...wanted].filter((n) => declared.has(n)).filter((n) => {
    const block = moduleText.slice(declared.get(n));
    const density = /mass_density\s*=\s*([0-9.eE+-]+)\s*kg\/m\^3/.exec(block.split(/\n\s*(?:export\s+|private\s+)?material\s/)[0]);
    return (density ? Number(density[1]) : null) !== tableDensity(labels.get(n) ?? n);
  });
  return { changed, differ };
}

function walk(target, files) {
  const stat = fs.statSync(target);
  if (stat.isDirectory()) {
    for (const entry of fs.readdirSync(target)) {
      if (['node_modules', 'target', '.git', 'dist', 'build'].includes(entry)) continue;
      walk(path.join(target, entry), files);
    }
  } else {
    files.push(target);
  }
}

function main(argv) {
  const check = argv.includes('--check');
  const showReport = argv.includes('--report');
  onlyRule = argv.find((arg) => arg.startsWith('--only='))?.slice('--only='.length) ?? null;
  const targets = argv.filter((arg) => !arg.startsWith('--'));
  const files = [];
  for (const target of targets) walk(target, files);
  let changed = 0;
  // Rule `material_table` runs alone, one project per folder given.
  if (onlyRule === 'material_table') {
    for (const target of targets) {
      const root = path.resolve(target);
      const { changed: written, differ } = materialTableProject(root, files.map((f) => path.resolve(f)), check);
      for (const file of written) console.log(`${check ? 'would convert' : 'converted'} ${file}`);
      for (const name of differ) console.log(`${root}: materials.module declares ${name} with another density than the table (${tableDensity(name)} kg/m^3)`);
      changed += written.length;
    }
    console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
    if (check && changed) process.exit(1);
    return;
  }
  for (const file of files) {
    if (!/\.(part|assembly|drawing|circuit|layout|module|md|mdx|rs|ts|tsx)$/.test(file)) continue;
    // The converter and its guide show the old forms on purpose.
    if (file.endsWith('convert-074.mjs') || file.endsWith('converting-to-074.md')) continue;
    const text = fs.readFileSync(file, 'utf8');
    const report = [];
    const converted = convertFile(file, text, report);
    if (showReport && report.length) console.log(`${file}: ${[...new Set(report)].join(', ')}`);
    if (converted !== text) {
      changed++;
      if (check) console.log(`would convert ${file}`);
      else fs.writeFileSync(file, converted);
    }
  }
  // Rule `materials`: `.fea` material libraries become `.module` files, and the imports that
  // name them (in `.fea` and design files) name the `.module`.
  if (!onlyRule || onlyRule === 'materials') {
    const libraries = new Set();
    for (const file of files) {
      if (!file.endsWith('.fea')) continue;
      const text = fs.readFileSync(file, 'utf8');
      if (isMaterialLibrary(text)) libraries.add(file.replace(/\.fea$/, ''));
    }
    for (const file of files) {
      if (!/\.(fea|part|assembly|module)$/.test(file) || !fs.existsSync(file)) continue;
      const text = fs.readFileSync(file, 'utf8');
      const library = libraries.has(file.replace(/\.fea$/, '')) && file.endsWith('.fea');
      const converted = materialImportsRule(library ? materialsRule(text) : text, file, libraries);
      const target = library ? file.replace(/\.fea$/, '.module') : file;
      if (converted === text && target === file) continue;
      changed++;
      if (check) console.log(`would convert ${file}${target !== file ? ` to ${target}` : ''}`);
      else {
        fs.writeFileSync(target, converted);
        if (target !== file) fs.unlinkSync(file);
      }
    }
  }
  // Rule `module`: library `.circuit` files become `.module` files (their importers were
  // rewritten above, by the file each import names).
  for (const file of onlyRule ? [] : files) {
    if (dialectOf(file) !== 'circuit' || !isLibrarySource(fs.readFileSync(file, 'utf8'))) continue;
    const renamed = file.replace(/\.circuit$/, '.module');
    changed++;
    if (check) console.log(`would rename ${file} to ${renamed}`);
    else fs.renameSync(file, renamed);
  }
  console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
  if (check && changed) process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main(process.argv.slice(2));
}
