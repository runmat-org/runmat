// The Engineering Model Language (EML) reference pages generated from the compiler's own tables, so the
// docs list exactly the words and diagnostic codes the compilers use:
//
//   docs/design/eml/reference/keywords.md          the `.fea` lexer keywords and contextual block words
//                                                  (fea-grammar.mjs VOCABULARY), the words every design
//                                                  file kind shares and each kind's declaration and
//                                                  statement words (runmat-language src/dialect.rs and
//                                                  the front-end registries in fea-grammar.mjs DESIGN_DIALECTS)
//   docs/design/eml/reference/diagnostic-codes.md  every stable code the EML checkers raise, read from the
//                                                  checkers' sources (CODE_SOURCES): code-shaped string
//                                                  literals outside tests, with the `///` comment of the
//                                                  enum variant or constant that names one
//
//   node scripts/docs/eml-reference.mjs            # print what would change; exit 1 when a page is stale
//   node scripts/docs/eml-reference.mjs --write    # rewrite both pages
//
// design.mjs fails its lint when a committed page differs from what this script writes.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { DESIGN_DIALECTS, designVocabulary, vocabulary } from "./fea-grammar.mjs";

export const KEYWORDS_PAGE = "docs/design/eml/reference/keywords.md";
export const CODES_PAGE = "docs/design/eml/reference/diagnostic-codes.md";
const DIALECT_SOURCE = "crates/runmat-language/src/dialect.rs";

/** The checkers whose sources hold EML diagnostic codes. */
export const CODE_SOURCES = [
    { root: "crates/runmat-language/src", checker: "the shared EML front end" },
    { root: "crates/runmat-analysis/language/src", checker: "the `.fea` checker" },
    { root: "crates/runmat-cad/src", checker: "the part, assembly and drawing checker" },
    { root: "crates/runmat-circuit/src", checker: "the circuit and board checker" },
    { root: "crates/runmat-lsp/src/core/design", checker: "the design value checker" },
];
/** Code-shaped literals that are not diagnostic codes: `.fea` output operation and geometry lowering ids, command menus. */
const NOT_CODES = [/^fea\.output\./, /^fea\.geometry\./, /\.menu$/];
// A code is a whole literal (`"cad.ref.not_generated"`) or opens a message (`"design.value.nondeterministic: …"`).
const CODE = /"((?:lang|fea|cad|circuit|design)\.[a-z_]+(?:\.[a-z_0-9]+)*)(?:"|: )/g;

/** What each code family covers, by prefix; the codes under it are read from the sources. */
const FAMILIES = [
    ["lang.syntax", "Text that doesn't parse, in every EML file kind."],
    ["lang.declaration", "The file's declaration: missing, more than one, named differently from its file, or an entry declared twice."],
    ["lang.import", "Imports: `use` lines, an import that writes a kind, a re-export outside a module, a name that doesn't resolve."],
    ["lang.statement", "A word that starts no statement here, and statements written in the wrong form."],
    ["lang.scope", "Scopes nested where they can't be, without a name, misplaced, or giving a field twice."],
    ["lang.record", "A record field set twice."],
    ["lang.value", "Values in the wrong form, and a unit for the wrong quantity."],
    ["lang.link", "Links a file doesn't take or writes wrongly."],
    ["lang.module", "`.module` files: declarations, materials and their fields."],
    ["lang.model", "A record the model doesn't read."],
    ["lang", "Other shared front-end checks."],
    ["fea.source", "`.fea` source text."],
    ["fea.module", "`.fea` module paths and source identity."],
    ["fea.binding", "`.fea` imports: names, materials, `.m` functions and designs."],
    ["fea.semantic", "`.fea` types, units, references, declarations, meshes, models, studies, outputs and displays."],
    ["fea.operation", "`.fea` operation calls."],
    ["fea", "Other `.fea` checks."],
    ["cad.ref", "References in parts and assemblies."],
    ["cad.xref", "Reads from other files."],
    ["cad.sketch", "Sketches."],
    ["cad.regen", "Regeneration."],
    ["cad.kernel", "Operations the geometry kernel could not build."],
    ["cad.asm", "Assemblies: designs, occurrences, mates, configurations, interference and clearance."],
    ["cad.fastener", "Fastener sets."],
    ["cad.explode", "Exploded views."],
    ["cad.drawing", "Drawings."],
    ["cad.pmi", "PMI references and semantics."],
    ["cad.import", "Imports in part, assembly and drawing files."],
    ["cad.model", "A record the model doesn't read."],
    ["cad.value", "Values in part, assembly and drawing files."],
    ["cad.property", "Properties."],
    ["cad", "Other part, assembly and drawing checks."],
    ["circuit.declaration", "A circuit file's declarations."],
    ["circuit.record", "Circuit records and lists."],
    ["circuit.value", "Circuit values and units."],
    ["circuit.simulation", "Simulation sections: analyses, sources, probes and measures."],
    ["circuit.layout", "Board layout files."],
    ["circuit.board", "Board items, the stackup and design rules."],
    ["circuit.footprint", "Footprints."],
    ["circuit.part", "Library parts."],
    ["circuit.symbol", "Symbols."],
    ["circuit.library", "Libraries that don't resolve or hold errors."],
    ["circuit", "Other circuit and board checks."],
    ["design", "Values computed by `.m` functions, and files waiting for designs or values to load."],
];
const familyOf = code => FAMILIES.find(([prefix]) => code.startsWith(prefix + "."))?.[0];

const testPath = path => /(^|\/)tests?(\/|\.rs$)|_tests?\.rs$/.test(path);

/** The `///` comment above the variant or constant a literal names, when the literal names one. */
function docAbove(lines, index) {
    const line = lines[index];
    if (!/#\[serde\(rename|^\s*(pub(\([a-z]+\))? )?const /.test(line)) return "";
    let at = index - 1;
    while (at >= 0 && /^\s*#\[/.test(lines[at])) at--;
    const doc = [];
    while (at >= 0 && /^\s*\/\/\//.test(lines[at])) doc.unshift(lines[at--].replace(/^\s*\/\/\/\s?/, ""));
    return doc.join(" ").trim();
}

/** [{ code, checker, doc }] for every diagnostic code in the checkers' sources. */
export function diagnosticCodes(source) {
    const codes = new Map();
    for (const { root, checker } of CODE_SOURCES) {
        if (!existsSync(join(source, root))) continue;
        const files = execFileSync("git", ["ls-files", "--", root], { cwd: source, encoding: "utf8" }).split("\n").filter(file => file.endsWith(".rs") && !testPath(file));
        for (const file of files) {
            const text = readFileSync(join(source, file), "utf8");
            const cut = text.search(/^#\[cfg\(test\)\]/m);
            const lines = (cut < 0 ? text : text.slice(0, cut)).split("\n");
            for (const [index, line] of lines.entries())
                for (const [, code] of line.matchAll(CODE)) {
                    if (code.split(".").length < 3 && !/^design\./.test(code)) continue;
                    if (NOT_CODES.some(pattern => pattern.test(code))) continue;
                    const doc = docAbove(lines, index);
                    const known = codes.get(code);
                    if (!known) codes.set(code, { code, checker, doc });
                    else if (!known.doc && doc) known.doc = doc;
                }
        }
    }
    return [...codes.values()].sort((a, b) => a.code.localeCompare(b.code));
}

/** Shared forms the parser reports as errors since 0.7.3, with what replaces them (runmat-language src/parser/design.rs). */
const REMOVED = new Map([
    ["runmat", "a version header line: the project's `runmat.toml` states the version in `runmat-version`"],
    ["std", "a version header line: the project's `runmat.toml` states the version in `runmat-version`"],
    ["use", "write `import`"],
]);

/** Word summaries from the dialect registry: the generic forms and `word_summary`. */
function wordSummaries(source) {
    const text = readFileSync(join(source, DIALECT_SOURCE), "utf8");
    const section = (from, to) => { const start = text.search(from); if (start < 0) return ""; const rest = text.slice(start); const end = rest.search(to); return end < 0 ? rest : rest.slice(0, end); };
    const words = new Map([...section(/pub const fn word\(self\)/, /^    \}/m).matchAll(/GenericForm::(\w+) => "([a-z_]+)"/g)].map(([, variant, word]) => [variant, word]));
    const summaries = new Map();
    for (const [, variant, summary] of section(/pub const fn summary\(self\)/, /^    \}/m).matchAll(/GenericForm::(\w+) => \{?\s*"((?:[^"\\]|\\.)*)"/g))
        if (words.has(variant)) summaries.set(words.get(variant), summary);
    for (const [, alternatives, summary] of section(/pub fn word_summary\(/, /^\}/m).matchAll(/((?:"[a-z_]+"\s*\|\s*)*"[a-z_]+")\s*=>\s*"((?:[^"\\]|\\.)*)"/g))
        for (const [, word] of alternatives.matchAll(/"([a-z_]+)"/g)) summaries.set(word, summary);
    return summaries;
}

const code = word => `\`${word}\``;
const inline = words => words.map(code).join(", ");
const FRONT = (description, keywords) => `---\ndescription: ${JSON.stringify(description)}\nkeywords: [${keywords.join(", ")}]\n---\n`;
const GENERATED = "<!-- Generated by scripts/docs/eml-reference.mjs from the compiler's registries; edit the registries or the script, not this page. -->";

export function keywordsPage(source) {
    const fea = new Map(vocabulary(source).map(group => [group.id, group.names]));
    const summaries = wordSummaries(source);
    const designs = DESIGN_DIALECTS.map(entry => ({ entry, groups: new Map(designVocabulary(source, entry).map(group => [group.id, group.names])) }));
    const shared = (id, predicate = () => true) => [...new Set(designs.flatMap(({ groups }) => groups.get(id) ?? []))].filter(predicate).sort();
    const out = [];
    out.push(FRONT("The keywords of Engineering Model Language (EML): the words every design file kind shares, each file kind's declaration and statement words, and the .fea keywords, generated from the compiler's registries.", ["EML keywords", "Engineering Model Language", "reserved words", ".fea keywords", "declarations", "statements", "clause words"]));
    out.push("# Keywords\n");
    out.push(GENERATED + "\n");
    out.push("Engineering Model Language (EML) reads every file kind with one grammar (see [EML grammar](/docs/eml/reference/grammar)). The grammar knows a few words; each file kind adds the words that head its declarations and statements, and checks them against its own registry after parsing. This page lists them as the compilers define them.\n");
    out.push("## Words every design file kind shares\n");
    out.push("`.part`, `.assembly`, `.drawing`, `.circuit`, `.circuit.layout` and `.module` files share these words. They are words, not reserved keywords: a file may still name an item `check` or `link`.\n");
    out.push("| Word | Meaning |\n|---|---|");
    const sharedWords = [...shared("generic forms"), ...shared("clauses", word => summaries.has(word)), ...shared("literals")].filter(word => !REMOVED.has(word));
    out.push(`| ${code("import")} | Brings in names from another file: \`import { plate } from "./plate.part"\`. |`);
    for (const word of [...new Set(sharedWords)].sort()) out.push(`| ${code(word)} | ${summaries.get(word) ?? ""} |`);
    out.push("");
    out.push(`These words are errors since 0.7.3, and the message names what to write: ${[...REMOVED].map(([word, by]) => `${code(word)} (${by})`).join(", ")}.\n`);
    out.push("## Words of each file kind\n");
    out.push("Each file kind's declaration words head its file-level declarations; its statement words head the statements and blocks inside them. Operations are the calls a statement applies, such as a part's feature kinds.\n");
    for (const { entry, groups } of designs) {
        out.push(`### .${entry.extension}\n`);
        const rows = [["Declarations", groups.get("declarations")], ["Statements", groups.get("statements")], ["Operations", groups.get("operations")], ["Clause words", (groups.get("clauses") ?? []).filter(word => !summaries.has(word))]];
        for (const [label, names] of rows) if (names?.length) out.push(`- **${label}:** ${inline(names)}`);
        out.push("");
    }
    out.push("### .fea\n");
    out.push("A `.fea` file reserves the lexer's keywords. A keyword can still be a segment of a reference, such as `load.end_traction` or `analysis.static`.\n");
    out.push(`- **Keywords:** ${inline(fea.get("keywords"))}`);
    out.push(`- **Block words:** ${inline(fea.get("statements"))}`);
    const declarations = shared("declarations");
    out.push("");
    out.push(`The declaration words of the design file kinds are ${inline(declarations)}. [Declarations](/docs/simulation/reference/declarations) lists every \`.fea\` declaration and member, and [Procedures](/docs/simulation/reference/procedures) every analysis step.\n`);
    out.push("## Read next\n");
    out.push("- [EML grammar](/docs/eml/reference/grammar)\n- [Diagnostic codes](/docs/eml/reference/diagnostic-codes)");
    return out.join("\n") + "\n";
}

export function codesPage(source) {
    const codes = diagnosticCodes(source);
    const out = [];
    out.push(FRONT("Every stable diagnostic code the Engineering Model Language (EML) checkers raise, by family, generated from the checkers' sources: lang.* for every file kind, fea.* for studies, cad.* for parts, assemblies and drawings, circuit.* for circuits and boards.", ["EML diagnostic codes", "error codes", "lang.syntax", "fea.semantic", "cad.ref", "circuit.value", "diagnostics"]));
    out.push("# Diagnostic codes\n");
    out.push(GENERATED + "\n");
    out.push(`Every diagnostic an Engineering Model Language (EML) check reports carries a stable code. The editor, \`runmat check --json\`, the agent and CI read the same code, so a script can match on it. The first segment names the checker: \`lang.*\` for rules every file kind shares, \`fea.*\` for \`.fea\` studies, \`cad.*\` for parts, assemblies and drawings, \`circuit.*\` for circuits and boards, and \`design.*\` for values computed by \`.m\` functions. [Checks and diagnostics](/docs/eml/checks-and-diagnostics) explains what a diagnostic holds and how root causes and cascades are reported.\n`);
    out.push(`This page lists ${codes.length} codes. Electrical (ERC) and design rule (DRC) findings carry their rule's name as their code, such as \`pin-unconnected\`; [Rules and checks](/docs/ecad/circuit/rules-and-checks) lists them.\n`);
    const byFamily = new Map();
    for (const entry of codes) {
        const family = familyOf(entry.code) ?? entry.code.split(".").slice(0, 2).join(".");
        byFamily.set(family, [...(byFamily.get(family) ?? []), entry]);
    }
    const order = FAMILIES.map(([prefix]) => prefix);
    const families = [...byFamily.keys()].sort((a, b) => (order.indexOf(a) < 0 ? 1e3 : order.indexOf(a)) - (order.indexOf(b) < 0 ? 1e3 : order.indexOf(b)) || a.localeCompare(b));
    let checker = "";
    const heading = { lang: "Every file kind (`lang.*`)", fea: "Studies (`fea.*`)", cad: "Parts, assemblies and drawings (`cad.*`)", circuit: "Circuits and boards (`circuit.*`)", design: "Computed values (`design.*`)" };
    for (const family of families) {
        const top = family.split(".")[0];
        if (top !== checker) { checker = top; out.push(`## ${heading[top] ?? top}\n`); }
        const entries = byFamily.get(family);
        const description = FAMILIES.find(([prefix]) => prefix === family)?.[1];
        out.push(`### ${family}\n`);
        if (description) out.push(description + "\n");
        out.push(inline(entries.map(entry => entry.code)) + "\n");
        const documented = entries.filter(entry => entry.doc);
        if (documented.length) {
            for (const entry of documented) out.push(`- ${code(entry.code)}: ${entry.doc}`);
            out.push("");
        }
    }
    out.push("## Read next\n");
    out.push("- [Checks and diagnostics](/docs/eml/checks-and-diagnostics)\n- [EML grammar](/docs/eml/reference/grammar)");
    return out.join("\n") + "\n";
}

/** [{ path, text }] of the generated pages. */
export function rmlReferencePages(source) {
    return [{ path: KEYWORDS_PAGE, text: keywordsPage(source) }, { path: CODES_PAGE, text: codesPage(source) }];
}

/** Pages whose committed text differs from what the registries generate (skipped without compiler sources). */
export function staleEmlReferencePages(source) {
    if (!existsSync(join(source, DIALECT_SOURCE))) return [];
    return rmlReferencePages(source).filter(page => !existsSync(join(source, page.path)) || readFileSync(join(source, page.path), "utf8") !== page.text).map(page => page.path);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const source = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
    if (process.argv.includes("--write")) {
        for (const page of rmlReferencePages(source)) writeFileSync(join(source, page.path), page.text);
        console.log(`eml-reference: wrote ${KEYWORDS_PAGE} and ${CODES_PAGE}`);
    } else {
        const stale = staleEmlReferencePages(source);
        for (const path of stale) console.log(`${path}: stale; run node scripts/docs/eml-reference.mjs --write`);
        console.log(`eml-reference: ${stale.length} stale pages`);
        process.exitCode = stale.length ? 1 : 0;
    }
}
