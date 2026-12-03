// node --test scripts/convert-project.test.mjs
// The in-memory project conversion that the command lines and RunMat Desktop share.
import assert from 'node:assert/strict';
import test from 'node:test';
import { ConvertProject, convertProject, designPass } from '../bindings/ts/src/convert/project.js';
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
