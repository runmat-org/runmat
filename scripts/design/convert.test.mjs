// node --test scripts/design/convert.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { withFolders, materialTableProject, labelName, tableDensity, tableColor, tableLining, tableDeclaration, materialNames, addMaterialImport, configurationInputsRule, fieldWiringRule, noHoleRule, placeholdersRule, boardUnitsRule, routesRule, callVariantsRule, probePinsRule, circuitImportsRule, layoutCircuitRule, moduleImportsRule, sheetsRule, sheetUnitsRule, convertDesignSource, convertMarkdown, convertRust, convertTypeScript, designPaths, importsRule, instanceInputsRule, isMaterialLibrary, materialsRule, materialImportsRule } from './convert.mjs';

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

test('a component names its library entry as its type', () => {
  const text = convertDesignSource([
    'circuit c {',
    '    sheet main {',
    '        component J1 = { part = "CONN-SH-4P" }',
    '        component R1 = { part = "R0402-10K", value = 10 kohm }',
    '        component C1 = { part = C0402, variants = { lite = { part = "C0805", value = 1 uF } } }',
    '        component U9 = { entity = buck, package = "SOT23" }',
    '    }',
    '}',
    '',
  ].join('\n'), 'circuit').text;
  assert.match(text, /component J1 : "CONN-SH-4P"\n/);
  assert.match(text, /component R1 : "R0402-10K" = \{ value = 10 kohm \}/);
  assert.match(text, /component C1 : C0402 = \{ variants = \{ lite = \{ device = "C0805"/);
  assert.match(text, /component U9 = \{ entity = buck/);
});

test('Rust format strings convert around their placeholders', () => {
  assert.equal(
    convertRust('format!("runmat 0.7\\nstd 1\\n\\npart {name} {{\\n    feature e = extrude(profile = sketch.s, through_all)\\n}}\\n")'),
    'format!("part {name} {{\\n    feature e = extrude(profile = sketch.s, through_all = true)\\n}}\\n")',
  );
});

test('a connection is a relation and its endpoints are references', () => {
  const text = convertDesignSource([
    'circuit c {',
    '    sheet main {',
    '        connect = [port.IN, net.IN, "R1.1", "net.+5V", U1."A.IN+", "instance.ch.SIG#2"]',
    '        no_erc = ["U1.12"]',
    '        instance ch : channel = { bind = { SIG = "net.X-1" } }',
    '    }',
    '}',
    '',
  ].join('\n'), 'circuit').text;
  assert.match(text, /connect \[port\.IN, net\.IN, R1\."1", net\."\+5V", U1\."A\.IN\+", instance\.ch\."SIG#2"\]/);
  assert.match(text, /no_erc = \[U1\."12"\]/);
  assert.match(text, /SIG = net\."X-1"/);
});

test('a body material is an assign relation', () => {
  assert.equal(
    converted('    material = { body = feature.pipe.body, material = material.pex }'),
    'part p {\n    assign material.pex to feature.pipe.body\n}\n',
  );
});

test('designs named from another file name that file', () => {
  const disk = {
    'w/plate.part': 'part plate {\n}\n',
    'w/parts/multi.part': 'part multi {\n    output arm = { body = feature.a.body }\n}\n',
    'w/sub/sub.assembly': 'assembly sub {\n}\n',
  };
  const folders = {
    list: (folder) => Object.entries(disk)
      .filter(([file]) => file.slice(0, file.lastIndexOf('/')) === folder)
      .map(([file, text]) => [file.slice(file.lastIndexOf('/') + 1), text]),
    isDir: (folder) => Object.keys(disk).some((file) => file.startsWith(`${folder}/`)),
  };
  const text = designPaths([
    'assembly top {',
    '    use part plate as p {',
    '        fixed = true',
    '    }',
    '    use part arm from "./parts" as a',
    '    use assembly sub from "./sub" @ "R2" as s',
    '    use part rivet from hardware as r',
    '    use part gone as g',
    '    fasteners f = { fastener = { family = { kind = part, name = plate } } }',
    '    mate m = { a = { frame = interface, part = plate, name = top } }',
    '}',
  ].join('\n'), 'w/top.assembly', folders);
  assert.match(text, /use part plate as p \{/);
  assert.match(text, /use part arm from "\.\/parts\/multi\.part" as a/);
  assert.match(text, /use assembly sub from "\.\/sub\/sub\.assembly" @ "R2" as s/);
  assert.match(text, /use part rivet from hardware as r/);
  assert.match(text, /use part gone as g/);
  assert.match(text, /family = \{ kind = part, name = plate \}/);
  assert.match(text, /frame = interface, part = plate, name = top/);
  const drawing = designPaths('drawing d {\n    view f = standard(model = { part = plate, from = ".." })\n}\n', 'w/sub/d.drawing', folders);
  assert.match(drawing, /model = \{ part = plate, from = "\.\.\/plate\.part" \}/);
});

test('a BOM column with no settings is a call', () => {
  const text = convertDesignSource('drawing d {\n    table parts = bom(view = front, spec = { columns = [{ column = { column = item } }] })\n}\n', 'drawing').text;
  assert.match(text, /columns = \[\{ column = item\(\) \}\]/);
});

test('use lines become imports and occurrences become instances', () => {
  const disk = {
    'w/plate.part': 'part plate {\n}\n',
    'w/parts/multi.part': 'part multi {\n    output arm = { body = feature.a.body }\n}\n',
    'w/+hardware/rivet.part': 'part rivet {\n}\n',
  };
  const folders = {
    list: (folder) => Object.entries(disk)
      .filter(([file]) => file.slice(0, file.lastIndexOf('/')) === folder)
      .map(([file, text]) => [file.slice(file.lastIndexOf('/') + 1), text]),
    isDir: (folder) => Object.keys(disk).some((file) => file.startsWith(`${folder}/`)),
  };
  const text = importsRule([
    'use material aluminum from "./materials"',
    'use "./lib" as lib',
    '',
    'assembly top {',
    '    use part plate as p {',
    '        fixed = true',
    '        override "rib@ribs[7]" {',
    '            suppressed = true',
    '            input.thickness = 2 mm',
    '        }',
    '    }',
    '    use part arm from "./parts/multi.part" @ "R2" as a',
    '    use part rivet from hardware as r',
    '    use lib.part.bolt as b',
    '    fasteners f = { fastener = { family = { kind = part, name = plate } } }',
    '    mate m = { a = { frame = interface, part = plate, name = top } }',
    '}',
  ].join('\n'), 'w/top.assembly', folders);
  assert.match(text, /^import \{ aluminum \} from "\.\/materials"\nimport \* as lib from "\.\/lib"\nimport \{ plate \} from "\.\/plate\.part"\nimport \{ arm \} from "\.\/parts\/multi\.part" @ "R2"\nimport \{ rivet \} from "\.\/\+hardware\/rivet\.part"\n\nassembly top/);
  assert.match(text, /    instance p : plate = \{\n        fixed = true\n        overrides = \{\n            "rib@ribs\[7\]" = \{ suppressed = true, inputs = \{ thickness = 2 mm \} \}\n        \}\n    \}/);
  assert.match(text, /instance a : arm\n/);
  assert.match(text, /instance r : rivet\n/);
  assert.match(text, /instance b : lib\.bolt\n/);
  assert.match(text, /family = plate \}/);
  assert.match(text, /frame = interface, part = plate, name = top/);
  const drawing = importsRule('drawing d {\n    view f = standard(model = { part = plate, from = "../plate.part" })\n}\n', 'w/sub/d.drawing', folders);
  assert.equal(drawing, 'import { plate } from "../plate.part"\n\ndrawing d {\n    view f = standard(model = plate)\n}\n');
});

test('a design imported twice under one name takes an alias', () => {
  const text = convertDesignSource('assembly a {\n    use part arm from "./x/arm.part" as l\n    use part arm from "./y/arm.part" as r\n}\n', 'assembly').text;
  assert.match(text, /import \{ arm \} from "\.\/x\/arm\.part"\nimport \{ arm as arm_2 \} from "\.\/y\/arm\.part"/);
  assert.match(text, /instance r : arm_2/);
});

test('circuit and board use lines become imports', () => {
  const disk = {
    'w/io.circuit': 'circuit io {\n}\n',
    'w/lib/parts.circuit': 'symbol meter = {\n}\n\npart "UTIL-120-240" = {\n}\n\npart MBJ = {\n}\n\npart "NOT-USED" = {\n}\n',
  };
  const folders = {
    list: (folder) => Object.entries(disk)
      .filter(([file]) => file.slice(0, file.lastIndexOf('/')) === folder)
      .map(([file, text]) => [file.slice(file.lastIndexOf('/') + 1), text]),
    isDir: (folder) => Object.keys(disk).some((file) => file.startsWith(`${folder}/`)),
  };
  assert.equal(circuitImportsRule('use circuit io\n\nlayout io {\n}\n', 'w/io.circuit.layout', folders), 'import { io } from "./io.circuit"\n\nlayout io {\n}\n');
  assert.equal(circuitImportsRule('use circuit io\n', null, folders), 'import { io } from "./io.circuit"\n');
  assert.equal(
    circuitImportsRule('use sheet buck from "./power" @ "R2" as reg\nuse "lib/conn" as conn\nuse library passives from "lib/passives"\n', 'w/top.circuit', folders),
    'import { buck as reg } from "./power" @ "R2"\nimport * as conn from "lib/conn"\nimport * as passives from "lib/passives"\n',
  );
  const text = 'use "lib/parts.circuit"\n\ncircuit s {\n    sheet main {\n        component T1 : "UTIL-120-240"\n        component J1 : MBJ\n    }\n}\n';
  assert.match(circuitImportsRule(text, 'w/s.circuit', folders), /^import \{ "UTIL-120-240", MBJ \} from "lib\/parts\.circuit"\n/);
});

test('a library circuit becomes a module, and its importers name the module', () => {
  const disk = {
    'w/io.circuit': 'circuit io {\n}\n',
    'w/lib/parts.circuit': 'part MBJ = {\n}\n',
    'w/lib/old.module': 'part X = {\n}\n',
  };
  const folders = {
    list: (folder) => Object.entries(disk)
      .filter(([file]) => file.slice(0, file.lastIndexOf('/')) === folder)
      .map(([file, text]) => [file.slice(file.lastIndexOf('/') + 1), text]),
    isDir: () => false,
  };
  const text = 'import { MBJ } from "lib/parts.circuit"\nimport { X } from "lib/old.circuit"\nimport { io } from "./io.circuit"\n';
  assert.equal(
    moduleImportsRule(text, 'w/top.circuit', folders),
    'import { MBJ } from "lib/parts.module"\nimport { X } from "lib/old.module"\nimport { io } from "./io.circuit"\n',
  );
});

test('a layout names its circuit', () => {
  const text = 'import { io as board } from "./io.circuit"\n\nlayout io {\n    outline = []\n}\n';
  assert.equal(layoutCircuitRule(text), 'import { io as board } from "./io.circuit"\n\nlayout io {\n    circuit = board\n    outline = []\n}\n');
  assert.equal(layoutCircuitRule(layoutCircuitRule(text)), layoutCircuitRule(text));
  assert.equal(convertDesignSource('import { io } from "./io.circuit"\n\nlayout io {\n}\n', 'circuit.layout').text, 'import { io } from "./io.circuit"\n\nlayout io {\n    circuit = io\n}\n');
});

test('a drawing sheet becomes a scope holding its views and tables', () => {
  const text = [
    'drawing d {',
    '    format a3 = { size = { size = iso, name = A3 }, title_block = [] }',
    '    sheet "1" = { format = a3, scale = [1, 2], projection = third_angle }',
    '',
    '    // The main view.',
    '    view front = standard(orientation = front, sheet = "1", model = d, at = [100, 100])',
    '    view top = projected(',
    '        from = front,',
    '        sheet = "1",',
    '        model = d,',
    '    )',
    '    annotation n = note(text = "X", view = front)',
    '    table bom = bom(view = front, sheet = "1")',
    '}',
    '',
  ].join('\n');
  const expected = [
    'drawing d {',
    '    format a3 = { size = { size = iso, name = A3 }, title_block = [] }',
    '',
    '    sheet s1 {',
    '        format = a3',
    '        scale = [1, 2]',
    '        projection = third_angle',
    '',
    '        // The main view.',
    '        view front = standard(orientation = front, model = d, at = [100, 100])',
    '        view top = projected(',
    '            from = front,',
    '            model = d,',
    '        )',
    '',
    '        table bom = bom(view = front)',
    '    }',
    '',
    '    annotation n = note(text = "X", view = front)',
    '}',
    '',
  ].join('\n');
  assert.equal(sheetsRule(text), expected);
  assert.equal(sheetsRule(expected), expected);
});

test('sheet positions carry their unit and scales are fractions', () => {
  const text = 'drawing d {\n    sheet s1 {\n        scale = [1, 2]\n        view front = standard(model = rig, at = [100, 82.5], scale = [1, 5])\n    }\n    annotation n = note(text = "A", view = front, at = [-3, 4] in)\n}\n';
  const expected = 'drawing d {\n    sheet s1 {\n        scale = 1/2\n        view front = standard(model = rig, at = [100, 82.5] mm, scale = 1/5)\n    }\n    annotation n = note(text = "A", view = front, at = [-3, 4] in)\n}\n';
  assert.equal(sheetUnitsRule(text), expected);
  assert.equal(sheetUnitsRule(expected), expected);
  assert.equal(convertDesignSource(text, 'drawing').text, expected);
});

test('board lengths and angles carry their unit', () => {
  const text = 'layout io {\n    outline = [[0, 0], [100, 0], [100, 80]]\n    footprint R1 = { package = R0402, at = [10.5, 20], rotation = 90 }\n    track GND = { layer = F.Cu, width = 12 mil, from = [0.1 in, 20], to = [30, 20] }\n    package R0402 = {\n        pads = [{ number = "1", size = [0.5, 0.6], at = [-0.5, 0], drill = { diameter = 1, slot = 2 } }],\n        courtyard = rect([-1, -0.5], [1, 0.5]),\n        fab = circle([0, 0], 0.5, width = 0.1)\n    }\n}\n';
  const expected = 'layout io {\n    outline = [[0, 0], [100, 0], [100, 80]] mm\n    footprint R1 = { package = R0402, at = [10.5, 20] mm, rotation = 90 deg }\n    track GND = { layer = F.Cu, width = 12 mil, from = [0.1 in, 20 mm], to = [30, 20] mm }\n    package R0402 = {\n        pads = [{ number = "1", size = [0.5, 0.6] mm, at = [-0.5, 0] mm, drill = { diameter = 1 mm, slot = 2 mm } }],\n        courtyard = rect([-1, -0.5] mm, [1, 0.5] mm),\n        fab = circle([0, 0] mm, 0.5 mm, width = 0.1 mm)\n    }\n}\n';
  assert.equal(boardUnitsRule(text, 'circuit.layout'), expected);
  assert.equal(boardUnitsRule(expected, 'circuit.layout'), expected);
  // In a circuit, only footprints and symbols: a schematic placement stays as written.
  const circuit = 'circuit c {\n    component R1 : R = { at = [10, 20] }\n}\nsymbol op = { pins = [{ name = A, at = [-5.08, 0], dir = right, length = 2.54 }] }\n';
  assert.equal(boardUnitsRule(circuit, 'circuit'), 'circuit c {\n    component R1 : R = { at = [10, 20] }\n}\nsymbol op = { pins = [{ name = A, at = [-5.08, 0] mm, dir = right, length = 2.54 mm }] }\n');
});

test('a net\'s tracks, arcs and vias become its route', () => {
  const text = 'layout io {\n    net GND\n    net SW\n    // the ground spine\n    track GND = { layer = F.Cu, width = 0.25 mm, from = [10, 20] mm, to = [30, 20] mm }\n    track = { layer = B.Cu, width = 0.2 mm, from = [1, 1] mm, to = [2, 2] mm }\n    arc SW = { layer = F.Cu, width = 0.25 mm, from = [0, 0] mm, mid = [1, 1] mm, to = [2, 0] mm }\n    track GND = { layer = B.Cu, width = 0.25 mm, from = [30, 20] mm, to = [30, 40] mm }\n    via SW = { at = [2, 0] mm, size = 0.6 mm, drill = 0.3 mm }\n    via GND = { at = [30, 20] mm, size = 0.6 mm, drill = 0.3 mm }\n    pour GND = { layers = [F.Cu], outline = [[0, 0], [5, 0], [5, 5]] mm }\n}\n';
  const expected = 'layout io {\n    net GND\n    net SW\n    route GND = {\n        tracks = [\n            // the ground spine\n            { layer = F.Cu, width = 0.25 mm, from = [10, 20] mm, to = [30, 20] mm },\n            { layer = B.Cu, width = 0.25 mm, from = [30, 20] mm, to = [30, 40] mm },\n        ]\n        vias = [\n            { at = [30, 20] mm, size = 0.6 mm, drill = 0.3 mm },\n        ]\n    }\n    route SW = {\n        tracks = [\n            { layer = F.Cu, width = 0.25 mm, from = [0, 0] mm, mid = [1, 1] mm, to = [2, 0] mm },\n        ]\n        vias = [\n            { at = [2, 0] mm, size = 0.6 mm, drill = 0.3 mm },\n        ]\n    }\n    route = {\n        tracks = [\n            { layer = B.Cu, width = 0.2 mm, from = [1, 1] mm, to = [2, 2] mm },\n        ]\n    }\n    pour GND = { layers = [F.Cu], outline = [[0, 0], [5, 0], [5, 5]] mm }\n}\n';
  assert.equal(routesRule(text), expected);
  assert.equal(routesRule(expected), expected);
  assert.equal(convertDesignSource(text, 'circuit.layout').text, expected);
});

test('a field that also holds plain values writes its variants as calls', () => {
  const text = 'drawing d {\n    format a3 = {\n        size = { size = iso, name = A3 }\n        title_block = [\n            { label = "Title", source = { source = literal, text = "Plate" } },\n            { label = "Scale", source = { source = scale } },\n        ]\n    }\n}\n';
  const expected = 'drawing d {\n    format a3 = {\n        size = iso(name = A3)\n        title_block = [\n            { label = "Title", source = literal(text = "Plate") },\n            { label = "Scale", source = scale() },\n        ]\n    }\n}\n';
  assert.equal(callVariantsRule(text), expected);
  assert.equal(callVariantsRule(expected), expected);
  assert.equal(convertDesignSource(text, 'drawing').text, expected);
  const part = 'part p {\n    export grid_a = datum(datum = { datum = feature, feature = grid_a })\n}\n';
  assert.equal(callVariantsRule(part), 'part p {\n    export grid_a = datum(datum = feature(feature = grid_a))\n}\n');
});

test('a simulation names its nets and pins by reference', () => {
  const text = 'circuit c {\n    simulation sim {\n        model q = { file = "models.lib" }\n        source v1 = { p = "net.+5V", n = net.GND, dc = 5 V }\n        probe = [net.VBAT, "net.+5V", "L1.1", "U.A.OUT", "U.IN+"]\n        measure ripple = { of = startup, peak_to_peak = "net.+5V", from = 1 ms }\n        tolerance r = { match = "R*", value = 1 % }\n    }\n}\n';
  const expected = 'circuit c {\n    simulation sim {\n        model q = { file = "models.lib" }\n        source v1 = { p = net."+5V", n = net.GND, dc = 5 V }\n        probe = [net.VBAT, net."+5V", L1."1", U.A.OUT, U."IN+"]\n        measure ripple = { of = startup, peak_to_peak = net."+5V", from = 1 ms }\n        tolerance r = { match = "R*", value = 1 % }\n    }\n}\n';
  assert.equal(probePinsRule(text), expected);
  assert.equal(probePinsRule(expected), expected);
});

test('field_wiring: package = none becomes wiring = field', () => {
  const text = 'part "BRK-20A" = {\n    manufacturer = "Sample"\n    package = none\n    symbol = breaker\n}\npart "X" = { package = "none", pins = [] }\npart "Y" = { package = nonexistent }\n';
  const expected = 'part "BRK-20A" = {\n    manufacturer = "Sample"\n    wiring = field\n    symbol = breaker\n}\npart "X" = { wiring = field, pins = [] }\npart "Y" = { package = nonexistent }\n';
  assert.equal(fieldWiringRule(text), expected);
  assert.equal(fieldWiringRule(expected), expected);
});

test('configuration_inputs: input values go in the inputs record', () => {
  const part = 'part p {\n    configuration long = { width = 120 mm, suppress = [feature.round], part_number = "BR-120" }\n    configuration plain = { suppress = [feature.round] }\n    configuration empty = {}\n}\n';
  const expected = 'part p {\n    configuration long = { inputs = { width = 120 mm }, suppress = [feature.round], part_number = "BR-120" }\n    configuration plain = { suppress = [feature.round] }\n    configuration empty = {}\n}\n';
  assert.equal(configurationInputsRule(part, 'part'), expected);
  assert.equal(configurationInputsRule(expected, 'part'), expected);
  const long = 'part p {\n    configuration wall = {\n        length = 6.1 m\n        height = 2.4 m\n        openings = [\n            1,\n        ]\n        description = "Wall A"\n    }\n}\n';
  const longExpected = 'part p {\n    configuration wall = {\n        inputs = {\n            length = 6.1 m\n            height = 2.4 m\n            openings = [\n                1,\n            ]\n        }\n        description = "Wall A"\n    }\n}\n';
  assert.equal(configurationInputsRule(long, 'part'), longExpected);
  const assembly = 'assembly a {\n    configuration tall = { overrides = { gap = 30 mm }, suppress = [spare] }\n}\n';
  assert.equal(configurationInputsRule(assembly, 'assembly'), 'assembly a {\n    configuration tall = { inputs = { gap = 30 mm }, suppress = [spare] }\n}\n');
});

test('placeholders: a footprint text names its field as {name}', () => {
  const text = 'fab = [rect([-1, -1] mm, [1, 1] mm), text([0, 0] mm, "${REFERENCE}"), text([0, 1] mm, "{x} ${VALUE}")]\nmodel = "${RUNMAT_3DMODELS}/a.step"\n';
  const expected = 'fab = [rect([-1, -1] mm, [1, 1] mm), text([0, 0] mm, "{reference}"), text([0, 1] mm, "{{x}} {value}")]\nmodel = "${RUNMAT_3DMODELS}/a.step"\n';
  assert.equal(placeholdersRule(text), expected);
  assert.equal(placeholdersRule(expected), expected);
});

test('no_hole: drill = none becomes drill = no_hole', () => {
  const text = '{ number = "1", shape = circle, size = [1, 1] mm, layers = through, drill = none }\n{ drill = 1 mm }\nnone_drill = none\n';
  const expected = '{ number = "1", shape = circle, size = [1, 1] mm, layers = through, drill = no_hole }\n{ drill = 1 mm }\nnone_drill = none\n';
  assert.equal(noHoleRule(text), expected);
  assert.equal(noHoleRule(expected), expected);
  assert.equal(convertDesignSource('footprint f = {\n    pads = [{ number = "1", layers = through, drill = none }]\n}\n', 'module').text.includes('drill = no_hole'), true);
});

test('materials: a .fea material library becomes a .module of material records', () => {
  const fea = 'material copper {\n    mass_density = 8960 kg/m^3\n    thermal {\n        conductivity = 400 W/m/K\n        specific_heat = 385 J/kg/K\n    }\n}\n';
  assert.equal(isMaterialLibrary(fea), true);
  assert.equal(materialsRule(fea), 'material copper = {\n    mass_density = 8960 kg/m^3\n    thermal = {\n        conductivity = 400 W/m/K\n        specific_heat = 385 J/kg/K\n    }\n}\n');
  const study = 'material copper {\n    mass_density = 1 kg/m^3\n}\nstudy s {\n}\n';
  assert.equal(isMaterialLibrary(study), false);
  assert.equal(materialsRule(study), study);
  const libraries = new Set(['/w/materials/copper']);
  assert.equal(
    materialImportsRule('import { copper } from "./materials/copper.fea"\nimport { beam } from "./beam.fea"\n', '/w/study.fea', libraries),
    'import { copper } from "./materials/copper.module"\nimport { beam } from "./beam.fea"\n',
  );
});

test('instance_inputs: an instance sets inputs = { … }', () => {
  const one = 'assembly a {\n    instance l : arm = {\n        configuration = { select = inputs, values = { side = 34 mm } }\n    }\n}\n';
  assert.equal(instanceInputsRule(one), 'assembly a {\n    instance l : arm = {\n        inputs = { side = 34 mm }\n    }\n}\n');
  const many = 'assembly a {\n    instance l : arm = {\n        configuration = {\n            select = inputs\n            values = {\n                side = 34 mm\n                depth = 2 mm\n            }\n        }\n        fixed = true\n    }\n}\n';
  assert.equal(instanceInputsRule(many), 'assembly a {\n    instance l : arm = {\n        inputs = {\n            side = 34 mm\n            depth = 2 mm\n        }\n        fixed = true\n    }\n}\n');
  assert.equal(instanceInputsRule(instanceInputsRule(many)), instanceInputsRule(many));
  const hand = '        hand = opposite(source = { definition = { kind = part, name = s } }, configuration = { select = inputs, values = { side = -1 } }, point = [0 mm, 0 mm, 0 mm])\n';
  assert.equal(instanceInputsRule(hand), hand);
  assert.equal(instanceInputsRule('        configuration = {\n            select = inputs\n            values = { a = 1 mm }\n        }\n'), '        inputs = { a = 1 mm }\n');
});

test('material_table: the densities the 0.7.2 table gave, most specific name first', () => {
  assert.equal(tableDensity('material.aluminum_7075'), 2810);
  assert.equal(tableDensity('aluminum'), 2700);
  assert.equal(tableDensity('steel_300m'), 7850);
  assert.equal(tableDensity('glass_filled_nylon'), 1360);
  assert.equal(tableDensity('S235'), 7850);
  assert.equal(tableDensity('material.gypsum_board'), 700);
  assert.equal(tableDensity('material.fiberglass_batt'), 20);
  assert.equal(tableDensity('material.douglas_fir_lumber'), 530);
  assert.equal(tableDensity('steps'), null);
  assert.equal(tableDensity('li_ion_prismatic'), null);
});

test('material_table: the color and section lining the 0.7.2 table gave', () => {
  assert.equal(tableColor('material.douglas_fir_lumber'), '#b88f61');
  assert.equal(tableLining('material.douglas_fir_lumber'), 'wood');
  // Glass-filled nylon is an opaque plastic, not glass.
  assert.equal(tableColor('glass_filled_nylon'), '#e6e6e0');
  assert.equal(tableColor('Aluminum 6061-T6'), '#c7ccd4');
  assert.equal(tableLining('aluminum_6061_t6'), null);
  assert.equal(tableColor('unobtainium'), null);
  assert.equal(
    tableDeclaration('xps_foam'),
    // Longer than 100 columns on one line: one field a line, as `runmat fmt` writes it.
    'material xps_foam = {\n    mass_density = 35 kg/m^3\n    color = "#94c2e0"\n    section_lining = rigid_insulation\n}\n',
  );
});

test('material_table: the materials a file names, not namespaces or comments', () => {
  const names = materialNames([
    'part p {',
    '    // material = material.copper',
    '    output a = { body = feature.b.body, material = material.oak }',
    '    output b = { body = feature.c.body, material = aluminum_2024 }',
    '    output c = { body = feature.d.body, material = lib.steel }',
    '    assign material.pex to feature.m.body',
    '}',
  ].join('\n'));
  assert.deepEqual([...names].sort(), ['aluminum_2024', 'oak', 'pex']);
  assert.equal(
    addMaterialImport('// A part.\npart p {\n}\n', ['oak'], '../materials.module'),
    '// A part.\n\nimport { oak } from "../materials.module"\n\npart p {\n}\n',
  );
  assert.equal(
    addMaterialImport('import { a } from "x"\n\npart p {\n}\n', ['oak'], './materials.module'),
    'import { a } from "x"\nimport { oak } from "./materials.module"\n\npart p {\n}\n',
  );
});

test('material_table: a material written as a label becomes a declared name with that label', () => {
  assert.equal(labelName('Aluminum 6061-T6'), 'aluminum_6061_t6');
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'material-label-'));
  const bracket = path.join(root, 'bracket.part');
  fs.writeFileSync(bracket, 'part bracket {\n    output b = {\n        body = feature.b.body,\n        material = "Aluminum 6061"\n    }\n}\n');
  const { changed } = materialTableProject(root, [bracket]);
  assert.equal(changed.length, 2);
  assert.equal(
    fs.readFileSync(bracket, 'utf8'),
    'import { aluminum_6061 } from "./materials.module"\n\npart bracket {\n    output b = {\n        body = feature.b.body,\n        material = material.aluminum_6061\n    }\n}\n',
  );
  assert.equal(
    fs.readFileSync(path.join(root, 'materials.module'), 'utf8'),
    '/// Aluminum 6061\nmaterial aluminum_6061 = { mass_density = 2700 kg/m^3, color = "#c7ccd4" }\n',
  );
  assert.deepEqual(materialTableProject(root, [bracket, path.join(root, 'materials.module')]).changed, []);
  fs.rmSync(root, { recursive: true });
});

test('material_table: a project module with the table densities, imported where named', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'material-table-'));
  fs.mkdirSync(path.join(root, 'frame'));
  const tube = path.join(root, 'frame', 'tube.part');
  const plate = path.join(root, 'plate.part');
  const module = path.join(root, 'materials.module');
  fs.writeFileSync(tube, 'part tube {\n    output t = { body = feature.b.body, material = material.steel_1018 }\n}\n');
  fs.writeFileSync(plate, 'import { aluminum } from "./lib/materials"\n\npart plate {\n    output p = { body = feature.b.body, material = material.aluminum }\n    output c = { body = feature.c.body, material = li_ion_cell }\n}\n');
  fs.writeFileSync(module, 'material aluminum = { mass_density = 2700 kg/m^3 }\n');
  const { changed, differ } = materialTableProject(root, [tube, plate, module]);
  assert.deepEqual(differ, []);
  assert.equal(changed.length, 3);
  assert.equal(
    fs.readFileSync(module, 'utf8'),
    'material aluminum = { mass_density = 2700 kg/m^3 }\n\nmaterial li_ion_cell = {}\n\nmaterial steel_1018 = { mass_density = 7850 kg/m^3, color = "#9ea3ab", section_lining = steel }\n',
  );
  assert.match(fs.readFileSync(tube, 'utf8'), /^import \{ steel_1018 \} from "\.\.\/materials\.module"\n\npart tube/);
  // The import from a source that does not exist moves to the project module.
  assert.match(fs.readFileSync(plate, 'utf8'), /^import \{ aluminum, li_ion_cell \} from "\.\/materials\.module"\n\npart plate/);
  // A second run changes nothing.
  assert.deepEqual(materialTableProject(root, [tube, plate, module]).changed, []);
  fs.rmSync(root, { recursive: true });
});

test('an interface frame written one entry per line names its design by import', () => {
  const folders = { list: (f) => (f === 'w/skel' ? [['skeleton.part', 'part skeleton {\n}\n']] : []), isDir: (f) => f === 'w/skel', exists: () => false };
  const source = [
    'runmat 0.7',
    'std 1',
    '',
    'assembly top {',
    '    mate m = {',
    '        a = {',
    '            frame = interface,',
    '            part = skeleton,',
    '            from = "./skel",',
    '            name = top,',
    '        }',
    '    }',
    '}',
    '',
  ].join('\n');
  const text = withFolders(folders, () => convertDesignSource(source, 'assembly', 'w/top.assembly').text);
  assert.match(text, /^import \{ skeleton \} from "\.\/skel\/skeleton\.part"\n/);
  assert.match(text, /frame = interface\n\s+part = skeleton\n\s+name = top/);
  assert.doesNotMatch(text, /from = /);
});

test('converting a converted file changes nothing', () => {
  const folders = { list: (f) => (f === 'w' ? [['plate.part', 'part plate {\n}\n']] : []), isDir: (f) => f === 'w', exists: () => false };
  const once = withFolders(folders, () => convertDesignSource([
    'runmat 0.7',
    'std 1',
    '',
    'assembly top {',
    '    use part plate as p',
    '    mate m = { a = { frame = interface, part = plate, name = top } }',
    '    mate n = {',
    '        a = {',
    '            frame = interface',
    '            part = plate',
    '            name = side',
    '        }',
    '    }',
    '}',
    '',
  ].join('\n'), 'assembly', 'w/top.assembly').text);
  assert.equal((once.match(/^import /gm) ?? []).length, 1);
  const twice = withFolders(folders, () => convertDesignSource(once, 'assembly', 'w/top.assembly').text);
  assert.equal(twice, once);
});
