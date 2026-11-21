// node --test scripts/design/convert-074.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { convertDesignSource, convertMarkdown, convertRust, convertTypeScript } from './convert-074.mjs';

const part = (body) => `runmat 0.7\nstd 1\n\npart p {\n${body}\n}\n`;
const converted = (body, dialect = 'part') => convertDesignSource(dialect === 'part' ? part(body) : body, dialect).text;

test('the header goes', () => {
  assert.equal(converted('    let a = 1'), 'part p {\n    let a = 1\n}\n');
});

test('a word alone in a call becomes `word = true`, but not a sketch operand', () => {
  const text = converted([
    '    sketch s on origin.xy {',
    '        c = spline(points = [[0 mm, 0 mm], [1 mm, 1 mm]], closed)',
    '        constrain horizontal(l1)',
    '    }',
    '    feature body = extrude(profile = sketch.s, distance = 2 mm, suppressed)',
  ].join('\n'));
  assert.match(text, /closed = true\)/);
  assert.match(text, /constrain horizontal\(l1\)/);
  assert.match(text, /suppressed = true\)/);
});

test('renamed words', () => {
  const text = converted([
    '    region top : face = { select = [feature.b.face.end], expect = at_least_one }',
    '    publish top = region(region = top)',
    '    view hero = { from = [1, 0, 0], up = [0, 0, 1] }',
    '    output p = { body = feature.b.body, material = "material.oak" }',
  ].join('\n'));
  assert.match(text, /expect = one_or_more/);
  assert.match(text, /\n    export top = region\(region = top\)/);
  assert.match(text, /\n    camera hero = \{/);
  assert.match(text, /material = material\.oak \}/);
});

test('a tagged record becomes a call to its variant', () => {
  const text = convertDesignSource([
    'assembly a {',
    '    use part p from "./p" as p1 {',
    '        placement = { placement = offset, offset = { translation = [1 mm, 0 mm, 0 mm], rotation = { rotation = euler, yaw = 5 deg } } }',
    '    }',
    '}',
    '',
  ].join('\n'), 'assembly').text;
  assert.match(text, /placement = offset\(translation = \[1 mm, 0 mm, 0 mm\], rotation = euler\(yaw = 5 deg\)\)/);
});

test('multi-line records lose their commas; multi-line calls end with one', () => {
  const text = converted([
    '    output p = {',
    '        body = feature.b.body,',
    '        part_number = "P-1"',
    '    }',
    '    feature f = fillet(',
    '        edges = [feature.b.edge.e1],',
    '        radius = 1 mm',
    '    )',
  ].join('\n'));
  assert.match(text, /body = feature\.b\.body\n {8}part_number/);
  assert.match(text, /radius = 1 mm,\n {4}\)/);
});

test('circuit analyses and SPICE models', () => {
  const text = convertDesignSource([
    'circuit c {',
    '    simulation s {',
    '        model "Q1" = { library = "x.lib", subckt = Q, pins = [A, B] }',
    '        analysis r = ac { from = 1 Hz, to = 1 kHz, points = 10 }',
    '        analysis p = op {}',
    '    }',
    '}',
    '',
  ].join('\n'), 'circuit').text;
  assert.match(text, /spice_model "Q1" = \{/);
  assert.match(text, /analysis r : ac = \{ from = 1 Hz/);
  assert.match(text, /analysis p : op\n/);
});

test('embedded sources convert in Markdown, Rust and TypeScript', () => {
  assert.equal(convertMarkdown('```part\nrunmat 0.7\nstd 1\n\npart p {\n}\n```\n'), '```part\npart p {\n}\n```\n');
  assert.equal(convertRust('let s = "runmat 0.7\\nstd 1\\n\\npart p {\\n}\\n";'), 'let s = "part p {\\n}\\n";');
  assert.equal(convertTypeScript("const s = 'runmat 0.7\\nstd 1\\n\\npart p {\\n}\\n';"), "const s = 'part p {\\n}\\n';");
});

test('converting twice changes nothing more', () => {
  const once = converted('    feature body = extrude(profile = sketch.s, distance = 2 mm, through_all)');
  assert.equal(convertDesignSource(once, 'part').text, once);
});
