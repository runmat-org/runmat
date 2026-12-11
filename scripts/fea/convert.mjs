#!/usr/bin/env node
// Converts RunMat simulation studies (`.fea`) from the 0.7.2 syntax to Engineering Model Language
// (0.7.3).
//
//   node scripts/fea/convert.mjs [--check] <file or folder>…
//
// The rules live in bindings/ts/src/convert (fea.js, project.js), which RunMat Desktop's
// Convert project command also runs. This command line loads the files into a project, runs
// the study pass and writes the result. `--check` writes nothing and exits 1 when a file would
// change. `docs/design/eml/converting-from-072.md` is the reader's guide to the rules.

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { feaPass } from '../../bindings/ts/src/convert/project.js';
import { convertFile as convertWith } from '../../bindings/ts/src/convert/fea.js';
import { applyChanges, diskFallback, loadProject, toPosix, walk } from '../convert-disk.mjs';

export * from '../../bindings/ts/src/convert/fea.js';

/** `convertFile` reading the design files a study names from the disk. */
export function convertFile(file, text, read = (target) => diskFallback.read(target)) {
  return convertWith(toPosix(file), text, read);
}

function main(argv) {
  const check = argv.includes('--check');
  const project = loadProject(walk(argv.filter((arg) => !arg.startsWith('--'))), /\.(fea|md|mdx|rs)$/);
  feaPass(project);
  for (const conflict of project.conflicts) {
    console.error(`${conflict.study}: ${conflict.names.join(', ')} already declared differently in ${conflict.module}; moved to ${conflict.movedTo}`);
  }
  const changed = applyChanges(project, { check });
  console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
  if (check && changed) process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main(process.argv.slice(2));
}
