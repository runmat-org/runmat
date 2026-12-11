#!/usr/bin/env node
// Converts RunMat design sources from the 0.7.2 syntax to Engineering Model Language (0.7.3).
//
//   node scripts/design/convert.mjs [--check] [--report] [--only=<rule>] <file or folder>…
//
// The rules live in bindings/ts/src/convert (design.js, project.js), which RunMat Desktop's
// Convert project command also runs. This command line loads the files into a project, runs
// the design pass and writes the result. `--check` writes nothing and exits 1 when a file would
// change. `--only=material_table <project folder>…` writes each project's `materials.module`.
// `docs/design/eml/converting-from-072.md` is the reader's guide to the rules.

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ConvertProject, designPass, materialTablePass } from '../../bindings/ts/src/convert/project.js';
import { tableDensity } from '../../bindings/ts/src/convert/design.js';
import { applyChanges, diskFallback, loadProject, toPosix, walk } from '../convert-disk.mjs';

export * from '../../bindings/ts/src/convert/design.js';

const DESIGN_FILES = /\.(part|assembly|drawing|circuit|layout|module|fea|md|mdx|rs|ts|tsx)$/;

/**
 * Rule `material_table` for one project folder on disk: writes `<root>/materials.module` and
 * the imports (unless `check`). Returns `{ changed, differ }` as the project rule does.
 */
export function materialTableProject(root, files, check = false) {
  const project = new ConvertProject(files.filter((f) => /\.(part|assembly|module)$/.test(f)).map((f) => [toPosix(f), diskFallback.read(f)]), { fallback: diskFallback });
  const result = materialTablePass(project, toPosix(root));
  if (!check) applyChanges(project, { log: () => {} });
  return result;
}

function main(argv) {
  const check = argv.includes('--check');
  const showReport = argv.includes('--report');
  const only = argv.find((arg) => arg.startsWith('--only='))?.slice('--only='.length) ?? null;
  const targets = argv.filter((arg) => !arg.startsWith('--'));
  const files = walk(targets);
  let changed = 0;
  // Rule `material_table` runs alone, one project per folder given.
  if (only === 'material_table') {
    for (const target of targets) {
      const root = toPosix(target);
      const project = loadProject(files, /\.(part|assembly|module)$/);
      const { differ } = materialTablePass(project, root);
      changed += applyChanges(project, { check, log: (line) => console.log(line.replace(/^would convert/, check ? 'would convert' : 'converted')) });
      for (const name of differ) console.log(`${root}: materials.module declares ${name} with another density than the table (${tableDensity(name)} kg/m^3)`);
    }
    console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
    if (check && changed) process.exit(1);
    return;
  }
  const project = loadProject(files, DESIGN_FILES);
  designPass(project, { only, onReport: showReport ? (file, rules) => console.log(`${file}: ${rules.join(', ')}`) : null });
  changed = applyChanges(project, { check });
  console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
  if (check && changed) process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main(process.argv.slice(2));
}
