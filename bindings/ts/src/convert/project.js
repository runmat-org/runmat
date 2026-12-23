// Converts a whole project from 0.7.2 to Engineering Model Language (0.7.3) in memory.
//
// Files reference each other (imports, interface frames, material libraries that become
// `.module` files), so the converter works on every file of a project together. A
// `ConvertProject` holds the files as `/`-separated absolute paths and their text; the passes
// below rewrite, create and remove entries in it, and `changes()` reports the difference from
// the files it started with. Nothing here touches a disk: the command lines in
// `scripts/design/convert.mjs` and `scripts/fea/convert.mjs` load files into a project and
// write the result back, and RunMat Desktop's Convert project command does the same through
// its project file system.

import path from './posix-path.js';
import * as design from './design.js';
import * as fea from './fea.js';

/**
 * @typedef {{ read(file: string): string | undefined | null, list(folder: string): Array<[string, string]>, isDir(folder: string): boolean }} ConvertFallback
 * @typedef {{ path: string, before: string, after: string }} ConvertChanged
 * @typedef {{ path: string, after: string }} ConvertCreated
 * @typedef {{ path: string, before: string }} ConvertRemoved
 * @typedef {{ from: string, to: string, before: string, after: string }} ConvertRenamed
 * @typedef {{ changed: ConvertChanged[], created: ConvertCreated[], removed: ConvertRemoved[], renamed: ConvertRenamed[] }} ConvertChanges
 * @typedef {{ study: string, module: string, names: string[], movedTo: string }} ConvertMaterialConflict
 */

/** The model file extensions a project conversion reads and writes. */
export const MODEL_EXTENSIONS = ['.part', '.assembly', '.drawing', '.circuit', '.circuit.layout', '.fea', '.module'];

/** Whether `file` is a model file (`.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout`, `.fea` or `.module`). */
/** @param {string} file */
export function isModelFile(file) {
  return MODEL_EXTENSIONS.some((ext) => file.endsWith(ext));
}

/**
 * The files of one project, in memory. `files` is a Map or an iterable of `[path, text]`
 * pairs with absolute `/`-separated paths. `fallback` (optional) answers for files outside
 * the project: `{ read(path), list(folder), isDir(path) }`; the command line uses the disk.
 */
export class ConvertProject {
  /**
   * @param {Iterable<[string, string]>} files
   * @param {{ fallback?: ConvertFallback | null }} [options]
   */
  constructor(files, { fallback = null } = {}) {
    /** @type {Map<string, string>} */
    this.original = new Map(files);
    /** @type {Map<string, string>} */
    this.current = new Map(this.original);
    /** @type {Set<string>} */
    this.removed = new Set();
    /** @type {ConvertFallback | null} */
    this.fallback = fallback;
    /** The files the design and study passes changed in format (set by `convertProject`). @type {string[]} */
    this.oldFormatFiles = [];
    /**
     * The files a pass rewrote in format: a syntax, keyword or file change, not layout alone
     * (`design.LAYOUT_ONLY`). A renamed file is listed by its old path. @type {Set<string>}
     */
    this.formatChanged = new Set();
    /**
     * Materials a study declares under a name its folder's `materials.module` already declares
     * with different properties. Each moved to `movedTo` instead; a person picks which to keep.
     * @type {ConvertMaterialConflict[]}
     */
    this.conflicts = [];
  }

  /** Every file path, sorted. @returns {string[]} */
  files() {
    return [...this.current.keys()].sort();
  }

  /** @param {string} file @returns {string | undefined} */
  read(file) {
    if (this.current.has(file)) return this.current.get(file);
    if (this.removed.has(file) || !this.fallback) return undefined;
    return this.fallback.read(file) ?? undefined;
  }

  /** @param {string} file @param {string} text */
  write(file, text) {
    this.current.set(file, text);
    this.removed.delete(file);
  }

  /** @param {string} file */
  remove(file) {
    this.current.delete(file);
    this.removed.add(file);
  }

  /** @param {string} folder @returns {boolean} */
  isDir(folder) {
    const prefix = folder.endsWith('/') ? folder : `${folder}/`;
    for (const file of this.current.keys()) if (file.startsWith(prefix)) return true;
    return Boolean(this.fallback?.isDir(folder));
  }

  /** @param {string} file @returns {boolean} */
  exists(file) {
    return this.read(file) !== undefined || this.isDir(file);
  }

  /** `[name, text]` pairs of the design, circuit and module files directly in `folder`. */
  /** @param {string} folder @returns {Array<[string, string]>} */
  list(folder) {
    const prefix = folder.endsWith('/') ? folder : `${folder}/`;
    const listed = new Map();
    for (const [name, text] of this.fallback?.list(folder) ?? []) {
      if (!this.removed.has(prefix + name)) listed.set(name, text);
    }
    for (const [file, text] of this.current) {
      if (!file.startsWith(prefix)) continue;
      const name = file.slice(prefix.length);
      if (name.includes('/')) continue;
      if (design.LISTED_EXTENSIONS.some((ext) => name.endsWith(`.${ext}`))) listed.set(name, text);
    }
    return [...listed].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  }

  /** The folder access the design rules read other files through. */
  folders() {
    return { list: (folder) => this.list(folder), isDir: (folder) => this.isDir(folder), exists: (file) => this.exists(file) };
  }

  /**
   * What changed since the project was loaded: `changed` (same path, new text), `created`,
   * `removed`, and `renamed` pairs (a removed file whose `.module` counterpart was created).
   * Each entry carries `before` and/or `after` text.
   * @returns {ConvertChanges}
   */
  changes() {
    const changed = [];
    const created = [];
    const removed = [];
    for (const [file, after] of this.current) {
      if (!this.original.has(file)) created.push({ path: file, after });
      else if (this.original.get(file) !== after) changed.push({ path: file, before: this.original.get(file), after });
    }
    for (const [file, before] of this.original) if (!this.current.has(file)) removed.push({ path: file, before });
    const renamed = [];
    for (const gone of removed) {
      const target = gone.path.replace(/\.(fea|circuit)$/, '.module');
      const made = created.find((c) => c.path === target);
      if (target !== gone.path && made) renamed.push({ from: gone.path, to: target, before: gone.before, after: made.after });
    }
    const byPath = (a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0);
    return { changed: changed.sort(byPath), created: created.sort(byPath), removed: removed.sort(byPath), renamed };
  }
}

/**
 * The design pass (`scripts/design/convert.mjs`): converts every design file (and Markdown,
 * Rust and TypeScript sources holding design code), turns `.fea` material libraries into
 * `.module` files and renames library `.circuit` files to `.module`. `only` applies one rule,
 * as `--only=<rule>`; `onReport(file, rules)` receives the rules applied to Rust sources.
 */
/**
 * @param {ConvertProject} project
 * @param {{ only?: string | null, onReport?: ((file: string, rules: string[]) => void) | null }} [options]
 */
export function designPass(project, { only = null, onReport = null } = {}) {
  design.withOnlyRule(only, () => design.withFolders(project.folders(), () => {
    for (const file of project.files()) {
      if (!/\.(part|assembly|drawing|circuit|layout|module|md|mdx|rs|ts|tsx)$/.test(file)) continue;
      // The guide shows the old forms on purpose.
      if (file.endsWith('converting-from-072.md')) continue;
      const text = project.read(file);
      const report = [];
      const dialect = design.dialectOf(file);
      let converted;
      if (dialect) {
        const result = design.convertDesignSource(text, dialect, file);
        converted = result.text;
        if (converted !== text && design.changesFormat(result.rules)) project.formatChanged.add(file);
      } else {
        converted = design.convertFile(file, text, report);
        if (converted !== text) project.formatChanged.add(file);
      }
      if (onReport && report.length) onReport(file, [...new Set(report)]);
      if (converted !== text) project.write(file, converted);
    }
    // Rule `materials`: `.fea` material libraries become `.module` files, and the imports that
    // name them (in `.fea` and design files) name the `.module`.
    if (!only || only === 'materials') {
      const libraries = new Set();
      for (const file of project.files()) {
        if (file.endsWith('.fea') && design.isMaterialLibrary(project.read(file))) libraries.add(file.replace(/\.fea$/, ''));
      }
      for (const file of project.files()) {
        if (!/\.(fea|part|assembly|module)$/.test(file)) continue;
        const text = project.read(file);
        if (text === undefined) continue;
        const library = file.endsWith('.fea') && libraries.has(file.replace(/\.fea$/, ''));
        const converted = design.materialImportsRule(library ? design.materialsRule(text) : text, file, libraries);
        const target = library ? file.replace(/\.fea$/, '.module') : file;
        if (converted === text && target === file) continue;
        project.formatChanged.add(file);
        project.write(target, converted);
        if (target !== file) project.remove(file);
      }
    }
    // Rule `module`: library `.circuit` files become `.module` files (their importers were
    // rewritten above, by the file each import names).
    if (!only) {
      for (const file of project.files()) {
        if (design.dialectOf(file) !== 'circuit') continue;
        const text = project.read(file);
        if (!design.isLibrarySource(text)) continue;
        project.formatChanged.add(file);
        project.write(file.replace(/\.circuit$/, '.module'), text);
        project.remove(file);
      }
    }
  }));
  return project;
}

/**
 * The study pass (`scripts/fea/convert.mjs`): converts every `.fea` study (and `fea` blocks in
 * Markdown and `.fea` sources in Rust), then moves materials to `.module` files: material
 * libraries become `.module` files, their importers name the `.module`, and each study's own
 * materials move to `materials.module` beside it (see `moveStudyMaterials`).
 */
/** @param {ConvertProject} project */
export function feaPass(project) {
  const read = (file) => project.read(file);
  for (const file of project.files()) {
    if (!/\.(fea|md|mdx|rs)$/.test(file)) continue;
    if (file.endsWith('converting-to-074.md') || file.endsWith('converting-from-072.md')) continue;
    const text = project.read(file);
    const converted = fea.convertFile(file, text, read);
    if (converted !== text) {
      project.formatChanged.add(file);
      project.write(file, converted);
    }
  }
  const studies = project.files().filter((file) => file.endsWith('.fea'));
  const libraries = new Set(studies.filter((file) => design.isMaterialLibrary(project.read(file))).map((file) => file.replace(/\.fea$/, '')));
  for (const file of studies) {
    const text = project.read(file);
    if (libraries.has(file.replace(/\.fea$/, ''))) {
      project.formatChanged.add(file);
      project.write(file.replace(/\.fea$/, '.module'), fea.materialLibraryModule(text));
      project.remove(file);
      continue;
    }
    let converted = design.materialImportsRule(text, file, libraries);
    if (fea.declaresMaterials(converted)) converted = moveStudyMaterials(project, file, converted);
    if (converted !== text) {
      project.formatChanged.add(file);
      project.write(file, converted);
    }
  }
  return project;
}

/**
 * Rule `materials` for one study's own materials: they move to the `materials.module` beside it.
 * A material that module already declares with the same properties is imported from it; one it
 * lacks is added. A material whose name it declares with different properties moves to
 * `<study>.materials.module` and is recorded in `project.conflicts`. Returns the study text.
 * @param {ConvertProject} project
 * @param {string} file
 * @param {string} text
 * @returns {string}
 */
function moveStudyMaterials(project, file, text) {
  const folder = path.dirname(file);
  const shared = path.join(folder, 'materials.module');
  const ownName = `${path.basename(file, '.fea')}.materials.module`;
  const existing = project.read(shared);
  const declared = fea.moduleMaterials(existing ?? '');
  const probe = fea.extractMaterials(text, './materials.module');
  if (!probe) return text;
  const clashes = probe.records
    .filter((record) => declared.has(record.name) && !fea.sameMaterial(declared.get(record.name) ?? '', record.text))
    .map((record) => record.name);
  const moved = clashes.length
    ? fea.extractMaterials(text, (name) => (clashes.includes(name) ? `./${ownName}` : './materials.module'))
    : probe;
  if (!moved) return text;
  const added = moved.records.filter((record) => !declared.has(record.name)).map((record) => record.text);
  if (added.length) {
    const before = existing === undefined || existing.trim() === '' ? '' : `${existing.replace(/\n+$/, '')}\n\n`;
    project.write(shared, `${before}${added.join('\n\n')}\n`);
  }
  if (clashes.length) {
    const own = moved.records.filter((record) => clashes.includes(record.name)).map((record) => record.text);
    project.write(path.join(folder, ownName), `${own.join('\n\n')}\n`);
    project.conflicts.push({ study: file, module: shared, names: clashes, movedTo: path.join(folder, ownName) });
  }
  return moved.study;
}

/** Rule `material_table` for the project folder `root` (see `design.materialTableProject`). */
/**
 * @param {ConvertProject} project
 * @param {string} [root]
 * @returns {{ changed: string[], differ: string[] }}
 */
export function materialTablePass(project, root = '/') {
  return design.materialTableProject(root, project);
}

/** The RunMat version a converted project's `runmat.toml` states. */
export const RUNMAT_VERSION = '0.7.3';

/**
 * A `[package] name` for the project folder `folder`: lower case, runs of characters other than
 * letters, digits, `_` and `-` become one `-`, and `project` when nothing is left.
 * @param {string | null | undefined} folder
 * @returns {string}
 */
export function packageName(folder) {
  const name = String(folder ?? '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/-{2,}/g, '-')
    .replace(/^[-_]+|[-_]+$/g, '');
  return name || 'project';
}

/**
 * The smallest `runmat.toml` RunMat 0.7.3 accepts for a project: the package name, the RunMat
 * version and the project folder as the source root.
 * @param {string} name
 * @returns {string}
 */
export function minimalManifest(name) {
  return `[package]\nname = "${packageName(name)}"\nrunmat-version = "${RUNMAT_VERSION}"\n\n[sources]\nroots = ["."]\n`;
}

/**
 * Rule `manifest`: a project needs a `runmat.toml` (or `runmat.json`) at its root to state its
 * RunMat version and for the whole-project check to run. When `root` has neither, the pass adds
 * the minimal `runmat.toml`, named after `name` (default: the root folder's name). An existing
 * manifest is left as it is. Returns the path written, or null.
 * @param {ConvertProject} project
 * @param {{ root?: string, name?: string | null }} [options]
 * @returns {string | null}
 */
export function manifestPass(project, { root = '/', name = null } = {}) {
  const toml = path.join(root, 'runmat.toml');
  if (project.read(toml) !== undefined || project.read(path.join(root, 'runmat.json')) !== undefined) return null;
  project.write(toml, minimalManifest(name ?? path.basename(root)));
  return toml;
}

/**
 * Converts the model files of one project: the design pass, the study pass and the material
 * table, in that order, as the guide's command-line steps run them, then adds a `runmat.toml`
 * when the project has none (`manifestPass`). `files` maps absolute `/`-separated paths (the
 * project root is `root`) to text; pass the root's `runmat.toml` or `runmat.json` when it has
 * one, so the pass leaves it alone. `name` names a new manifest's package (default: the root
 * folder's name). Returns the `ConvertProject`; `changes()` lists what to write and
 * `oldFormatFiles` the files the design and study passes changed in format, which are the files
 * written for 0.7.2. A file the passes only lay out again (a comma after the last item of a
 * multi-line list) is not one of them, though `changes()` still lists its new text.
 */
/**
 * @param {Iterable<[string, string]>} files
 * @param {{ root?: string, name?: string | null, manifest?: boolean }} [options]
 * @returns {ConvertProject}
 */
export function convertProject(files, { root = '/', name = null, manifest = true } = {}) {
  const project = new ConvertProject(files);
  designPass(project);
  feaPass(project);
  const afterLanguage = project.changes();
  // A file the passes only laid out again (a comma after a multi-line list's last item) is
  // already in the current format.
  project.oldFormatFiles = [
    ...afterLanguage.changed.map((c) => c.path),
    ...afterLanguage.removed.map((r) => r.path),
  ].filter((file) => isModelFile(file) && project.formatChanged.has(file)).sort();
  if (project.oldFormatFiles.length) materialTablePass(project, root);
  if (manifest) manifestPass(project, { root, name });
  return project;
}
