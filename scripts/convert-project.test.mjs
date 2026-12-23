// node --test scripts/convert-project.test.mjs
// The in-memory project conversion that the command lines and RunMat Desktop share.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ConvertProject, convertProject, designPass, manifestPass, packageName } from '../bindings/ts/src/convert/project.js';
import posix from '../bindings/ts/src/convert/posix-path.js';

const project = () => new Map([
  ['/parts/plate.part', 'runmat 0.7\nstd 1\n\npart plate {\n    feature body = extrude(profile = sketch.s, distance = 2 mm, suppressed)\n}\n'],
  ['/top.assembly', 'runmat 0.7\nstd 1\n\nassembly top {\n    use part plate from "./parts" as p\n    mate m = {\n        a = {\n            frame = interface,\n            part = plate,\n            from = "./parts",\n            name = top,\n        }\n    }\n}\n'],
  ['/materials/steel.fea', 'material steel {\n    elastic {\n        youngs_modulus = 200 GPa\n    }\n}\n'],
  ['/study.fea', 'import material steel from "./materials/steel.fea"\n\nstudy s {\n    static_correction = none\n}\n'],
  ['/done.part', 'part done {\n}\n'],
]);

test('a project converts together: imports name files, libraries become modules', () => {
  const converted = convertProject(project());
  const { changed, renamed } = converted.changes();
  assert.deepEqual(converted.oldFormatFiles, ['/materials/steel.fea', '/parts/plate.part', '/study.fea', '/top.assembly']);
  assert.deepEqual(renamed.map((r) => [r.from, r.to]), [['/materials/steel.fea', '/materials/steel.module']]);
  const top = converted.read('/top.assembly');
  assert.match(top, /^import \{ plate \} from "\.\/parts\/plate\.part"\n/);
  assert.match(top, /instance p : plate/);
  assert.match(top, /frame = interface\n\s+part = plate\n\s+name = top/);
  assert.match(converted.read('/study.fea'), /import \{ steel \} from "\.\/materials\/steel\.module"/);
  assert.match(converted.read('/study.fea'), /static_correction = off/);
  assert.match(converted.read('/parts/plate.part'), /suppressed = true/);
  assert.ok(!changed.some((c) => c.path === '/done.part'));
});

test('converting a converted project changes nothing', () => {
  const once = convertProject(project());
  const twice = convertProject(once.current);
  assert.deepEqual(twice.oldFormatFiles, []);
  const { changed, created, removed } = twice.changes();
  assert.deepEqual([changed, created, removed], [[], [], []]);
});

test('a project with no old files has no changes', () => {
  const converted = convertProject(new Map([['/a.part', 'part a {\n}\n']]));
  assert.deepEqual(converted.oldFormatFiles, []);
  assert.deepEqual(converted.changes().changed, []);
  assert.deepEqual(converted.changes().created.map((c) => c.path), ['/runmat.toml']);
  assert.deepEqual(convertProject(new Map([['/a.part', 'part a {\n}\n']]), { manifest: false }).changes().created, []);
});

test('a file that differs only in line-end commas is current', () => {
  // The reader takes a comma at the end of a record's line and a list's last item without one.
  const files = new Map([
    ['/tail.circuit.layout', 'layout tail {\n    package header = {\n        pads = [\n            { number = "1", at = [0, 0] mm },\n            { number = "2", at = [0, 1] mm }\n        ],\n        courtyard = rect([-1, -3] mm, [1, 3] mm),\n    }\n}\n'],
  ]);
  const converted = convertProject(files, { manifest: false });
  assert.deepEqual(converted.oldFormatFiles, []);
  // The layout is still offered as a change, and an old form beside the commas still counts.
  assert.deepEqual(converted.changes().changed.map((c) => c.path), ['/tail.circuit.layout']);
  const old = new Map([['/a.part', 'part a {\n    feature b = extrude(profile = sketch.s, distance = 2 mm, suppressed)\n    p = {\n        x = 1,\n    }\n}\n']]);
  assert.deepEqual(convertProject(old, { manifest: false }).oldFormatFiles, ['/a.part']);
});

test('current-format files written without a comma after a list\'s last item are not old', () => {
  // A current assembly and drawing whose multi-line lists end without a trailing comma: the
  // design pass lays them out with one, which is not a format change.
  const files = new Map([
    ['/rig.assembly', 'assembly rig {\n    exploded service = { steps = [\n        { id = lift, occurrences = [[{ name = a }]], motion = translate(direction = { direction = vector, vector = [0, 0, 1] }, distance = 18 mm) }\n    ] }\n}\n'],
    ['/rig.drawing', 'import { rig } from "./rig.assembly"\ndrawing rig {\n    format review = {\n        size = iso(name = A3)\n        title_block = [\n            { label = "Title", source = literal(text = "RIG") },\n            { label = "Rev", source = literal(text = "P1 / FOR REVIEW") }\n        ]\n    }\n}\n'],
  ]);
  const converted = convertProject(files, { manifest: false });
  assert.deepEqual(converted.oldFormatFiles, []);
  // The layout is still offered as a change.
  assert.deepEqual(converted.changes().changed.map((c) => c.path), ['/rig.assembly', '/rig.drawing']);
  assert.match(converted.read('/rig.assembly'), /distance = 18 mm\) \},\n/);
});

test('a project without runmat.toml gets the minimal one', () => {
  const converted = convertProject(project(), { name: 'Bracket Study (v2)' });
  const made = converted.changes().created.find((c) => c.path === '/runmat.toml');
  assert.equal(made.after, '[package]\nname = "bracket-study-v2"\nrunmat-version = "0.7.3"\n\n[sources]\nroots = ["."]\n');
  assert.ok(!converted.oldFormatFiles.includes('/runmat.toml'));
});

test('the manifest is named after the root folder, inside a root', () => {
  const converted = convertProject(new Map([['/w/My Rig/a.part', 'part a {\n}\n']]), { root: '/w/My Rig' });
  assert.match(converted.read('/w/My Rig/runmat.toml'), /^\[package\]\nname = "my-rig"\n/);
  assert.equal(converted.read('/runmat.toml'), undefined);
});

test('an existing runmat.toml or runmat.json is left as it is', () => {
  const toml = '[package]\nname = "mine"\n\n[sources]\nroots = ["src"]\n';
  const withToml = convertProject(new Map([...project(), ['/runmat.toml', toml]]));
  assert.equal(withToml.read('/runmat.toml'), toml);
  assert.ok(!withToml.changes().created.some((c) => c.path.endsWith('runmat.toml')));
  assert.ok(!withToml.changes().changed.some((c) => c.path.endsWith('runmat.toml')));
  const withJson = convertProject(new Map([...project(), ['/runmat.json', '{}']]));
  assert.equal(withJson.read('/runmat.toml'), undefined);
  assert.equal(manifestPass(new ConvertProject([['/runmat.toml', toml]])), null);
});

test('package names', () => {
  assert.equal(packageName('Café Rig'), 'cafe-rig');
  assert.equal(packageName('  --__ '), 'project');
  assert.equal(packageName(''), 'project');
  assert.equal(packageName('quad_copter-2'), 'quad_copter-2');
});

test('one rule alone', () => {
  const p = new ConvertProject(project());
  designPass(p, { only: 'materials' });
  assert.match(p.read('/parts/plate.part'), /^runmat 0\.7\n/);
  assert.match(p.read('/study.fea'), /from "\.\/materials\/steel\.module"/);
  assert.equal(p.read('/materials/steel.fea'), undefined);
});

test('posix paths', () => {
  assert.equal(posix.relative('/a/b', '/a/c/d.part'), '../c/d.part');
  assert.equal(posix.resolve('/a/b', '../c'), '/a/c');
  assert.equal(posix.join('w', './x', '../y'), 'w/y');
  assert.equal(posix.dirname('/a.part'), '/');
  assert.equal(posix.basename('/x/s.fea', '.fea'), 's');
});
