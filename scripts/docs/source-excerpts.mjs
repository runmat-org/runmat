/**
 * Presentation excerpts are exact slices of the packaged sources, never a second study. A
 * section reads the entry study, or `file` when it names another packaged file (the
 * `.module` that holds the study's materials); `files` maps each packaged path to its text.
 */
export function sourceExcerpts(source, sections = [], files = {}) {
  return sections.map(({ title, file, start, end }) => {
    const text = file === undefined ? source : files[file];
    if (text === undefined) throw new Error(`Example section '${title}' names a file outside the example`);
    const first = text.indexOf(start);
    const last = end === null ? text.length : text.indexOf(end, first + start.length);
    if (first < 0 || text.indexOf(start, first + start.length) !== -1 || last <= first) {
      throw new Error(`Example section '${title}' no longer matches its canonical source`);
    }
    return { title, content: text.slice(first, last).trim() };
  });
}
