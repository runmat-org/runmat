// Disk access for the converter command lines: loads files into a `ConvertProject` and writes
// its changes back. Node only; RunMat Desktop reads and writes through its project file system.
import fs from 'node:fs';
import path from 'node:path';
import { ConvertProject } from '../bindings/ts/src/convert/project.js';
import { LISTED_EXTENSIONS } from '../bindings/ts/src/convert/design.js';

/** An absolute `/`-separated path. */
export const toPosix = (file) => path.resolve(file).split(path.sep).join('/');

/** Answers for files outside the loaded set, from the disk. */
export const diskFallback = {
  read(file) {
    try {
      return fs.readFileSync(file, 'utf8');
    } catch {
      return undefined;
    }
  },
  list(folder) {
    try {
      return fs.readdirSync(folder)
        .filter((name) => LISTED_EXTENSIONS.some((ext) => name.endsWith(`.${ext}`)))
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
};

/** Every file under the targets (files or folders), skipping build and dependency folders. */
export function walk(targets) {
  const files = [];
  const visit = (target) => {
    const stat = fs.statSync(target);
    if (stat.isDirectory()) {
      for (const entry of fs.readdirSync(target)) {
        if (['node_modules', 'target', '.git', 'dist', 'build'].includes(entry)) continue;
        visit(path.join(target, entry));
      }
    } else {
      files.push(toPosix(target));
    }
  };
  for (const target of targets) visit(target);
  return files;
}

/** A project of the files whose names match `pattern`, read from the disk. */
export function loadProject(files, pattern) {
  return new ConvertProject(files.filter((file) => pattern.test(file)).map((file) => [file, fs.readFileSync(file, 'utf8')]), { fallback: diskFallback });
}

/**
 * Writes a project's changes to the disk (or, with `check`, lists them). Returns the number of
 * files written, renamed or removed. `log` prints one line per file.
 */
export function applyChanges(project, { check = false, log = console.log } = {}) {
  const { changed, created, removed, renamed } = project.changes();
  const renamedFrom = new Set(renamed.map((r) => r.from));
  const renamedTo = new Set(renamed.map((r) => r.to));
  let count = 0;
  for (const { path: file, after } of [...changed, ...created]) {
    if (renamedTo.has(file)) continue;
    count++;
    if (check) log(`would convert ${file}`);
    else fs.writeFileSync(file, after);
  }
  for (const { from, to, after } of renamed) {
    count++;
    if (check) log(`would convert ${from} to ${to}`);
    else fs.writeFileSync(to, after);
  }
  for (const { path: file } of removed) {
    if (!renamedFrom.has(file)) count++;
    if (!check) fs.unlinkSync(file);
  }
  return count;
}
