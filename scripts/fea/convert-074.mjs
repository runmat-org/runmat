#!/usr/bin/env node
// Converts RunMat simulation studies (`.fea`) from the 0.7.2 syntax to the 0.7.4 syntax.
//
// The conversion is mechanical. It keeps comments and layout, and it changes only the
// statements a rule names. `convertFeaSource` takes one file's text and returns the new text;
// the command line rewrites `.fea` files and `fea` code blocks in Markdown.
//
//   node scripts/fea/convert-074.mjs [--check] <file or folder>…
//
// `--check` writes nothing and exits 1 when a file would change. Every rule is listed in RULES;
// `docs/simulation/language/converting-to-074.md` is the reader's guide to them.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** The rules this converter applies, in order, for the conversion guide. */
export const RULES = [
  ['none_words', '`none` is not a word in 0.7.4: `static_correction = none` and `truncation_correction = none` become `= off`, and `compression = none` becomes `compression = uncompressed`.'],
];

/** The settings whose `none` value has a named replacement (rule `none_words`). */
export const NONE_WORDS = {
  static_correction: 'off',
  truncation_correction: 'off',
  compression: 'uncompressed',
};

const NONE_SETTING = new RegExp(
  `(^|[\\s{,(])(${Object.keys(NONE_WORDS).join('|')})(\\s*=\\s*)none(?![A-Za-z0-9_])`,
  'g',
);

/** The code of one line, split from its `//` comment (a `//` inside a string stays code). */
function splitComment(line) {
  let quote = null;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quote) {
      if (c === '\\') i++;
      else if (c === quote) quote = null;
    } else if (c === '"' || c === "'") {
      quote = c;
    } else if (c === '/' && line[i + 1] === '/') {
      return [line.slice(0, i), line.slice(i)];
    }
  }
  return [line, ''];
}

/** Converts one `.fea` source. Returns `{ text, rules }`. */
export function convertFeaSource(text) {
  const rules = new Set();
  const lines = text.split('\n').map((line) => {
    const [code, comment] = splitComment(line);
    const converted = code.replace(NONE_SETTING, (all, lead, key, eq) => {
      rules.add('none_words');
      return `${lead}${key}${eq}${NONE_WORDS[key]}`;
    });
    return converted + comment;
  });
  return { text: lines.join('\n'), rules: [...rules] };
}

/** Converts the `fea` code blocks of a Markdown page. */
export function convertMarkdown(text) {
  return text.replace(/(^|\n)(```fea[^\n]*\n)([\s\S]*?)(\n```)/g, (all, lead, open, body, close) =>
    `${lead}${open}${convertFeaSource(body).text}${close}`);
}

export function convertFile(file, text) {
  if (file.endsWith('.fea')) return convertFeaSource(text).text;
  if (/\.(md|mdx)$/.test(file)) return convertMarkdown(text);
  return text;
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
  const files = [];
  for (const target of argv.filter((arg) => !arg.startsWith('--'))) walk(target, files);
  let changed = 0;
  for (const file of files) {
    if (!/\.(fea|md|mdx)$/.test(file)) continue;
    // The guide shows the old forms on purpose.
    if (file.endsWith('converting-to-074.md')) continue;
    const text = fs.readFileSync(file, 'utf8');
    const converted = convertFile(file, text);
    if (converted !== text) {
      changed++;
      if (check) console.log(`would convert ${file}`);
      else fs.writeFileSync(file, converted);
    }
  }
  console.error(`${check ? 'would convert' : 'converted'} ${changed} file(s)`);
  if (check && changed) process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
  main(process.argv.slice(2));
}
