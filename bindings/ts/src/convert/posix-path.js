// The path operations the converters use, on `/`-separated paths, so the same code runs in
// Node and in the browser. The command lines pass absolute paths with `/` separators.

/** Collapses `.`, `..` and repeated separators. Keeps a leading `/`. */
export function normalize(p) {
  const absolute = p.startsWith('/');
  const out = [];
  for (const seg of p.split('/')) {
    if (seg === '' || seg === '.') continue;
    if (seg === '..') {
      if (out.length && out[out.length - 1] !== '..') out.pop();
      else if (!absolute) out.push('..');
      continue;
    }
    out.push(seg);
  }
  const joined = out.join('/');
  if (absolute) return `/${joined}`;
  return joined || '.';
}

export function join(...parts) {
  const filtered = parts.filter((p) => p !== '');
  return filtered.length ? normalize(filtered.join('/')) : '.';
}

/** `resolve(a, b, …)`: like `join`, restarting at each absolute part. */
export function resolve(...parts) {
  let at = '';
  for (const p of parts) at = p.startsWith('/') ? p : at ? `${at}/${p}` : p;
  return normalize(at);
}

export function dirname(p) {
  const n = normalize(p);
  const i = n.lastIndexOf('/');
  if (i < 0) return '.';
  if (i === 0) return '/';
  return n.slice(0, i);
}

export function basename(p, ext = '') {
  const base = normalize(p).split('/').pop() ?? '';
  return ext && base.endsWith(ext) && base !== ext ? base.slice(0, -ext.length) : base;
}

/** The path from `from` to `to`; both absolute or both relative to the same place. */
export function relative(from, to) {
  const a = normalize(from).split('/').filter((s) => s && s !== '.');
  const b = normalize(to).split('/').filter((s) => s && s !== '.');
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return [...a.slice(i).map(() => '..'), ...b.slice(i)].join('/');
}

export const sep = '/';

export default { normalize, join, resolve, dirname, basename, relative, sep };
