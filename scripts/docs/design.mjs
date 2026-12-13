// The design docs (docs/design): the Design tab's manual, its pages and the feature ledger the
// pages' "not yet in the current release" flags read.
//
// - docs/design/manual.json lists every page: id, route, title, group, order, summary,
//   keywords, narrative. The site builds the Design tab from it (sections in order of first
//   appearance) and keys each page `manual:design:<id>`.
// - docs/design/ledger.json holds one row per documented design feature that is not built yet
//   (status pending) or that has landed since (status release, landed_in). A page flags a pending
//   feature with [not yet in the current release](pending:<id>) or a ```part pending=<id> fence.
// - The examples are checked by crates/runmat-design-tools/tests/docs_snippets.rs, through the
//   same compilers the editor uses.
//
// - docs/design/clips.json lists the short flow videos the pages show. A page places one on its
//   own line as <!-- design:clip:<family>/<flow> --> (the site renders the video there, as it
//   renders the simulation pages' <!-- fea:example:... --> figures). Each clip has its alt text,
//   length and the base of its light and dark files: <base>-{light,dark}.{mp4,webm,webp}. The site
//   measures each clip's size from its files.
//
// `designDocsProblems` is the lint; `collectDesign` writes the export's design/ files.
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { readJson, copyInput } from "./documents.mjs";
import { fencedBlocks, headings, links, markdownFiles, parseFrontMatter, proseLines, readText } from "./markdown-scan.mjs";
import { staleEmlReferencePages } from "./eml-reference.mjs";

export const DESIGN_ROOT = "docs/design";
export const DESIGN_PREFIXES = ["/docs/eml", "/docs/mcad", "/docs/ecad", "/docs/get-started/first-part", "/docs/get-started/first-circuit"];
/** Fence languages the docs test compiles (the file extensions). */
export const DESIGN_LANGUAGES = ["part", "assembly", "drawing", "circuit", "circuit.layout"];
/** Other fences a design page may hold: MATLAB, `.fea`, shell commands, JSON and plain text. */
const OTHER_LANGUAGES = ["module", "matlab", "fea", "sh", "json", "text", "toml", "mermaid"];
const FENCE_ATTRIBUTES = ["file", "fragment", "pending", "fails", "m", "occt"];

export const hasDesignDocs = source => existsSync(join(source, DESIGN_ROOT, "manual.json"));

export function loadDesign(source) {
    const clipsPath = join(source, DESIGN_ROOT, "clips.json");
    return {
        manual: readJson(join(source, DESIGN_ROOT, "manual.json")),
        ledger: readJson(join(source, DESIGN_ROOT, "ledger.json")),
        clips: existsSync(clipsPath) ? readJson(clipsPath) : { clips: [] },
    };
}

/** A clip marker on its own line: <!-- design:clip:mcad/sketch -->. */
export const CLIP_MARKER = /^<!-- design:clip:([a-z0-9-]+\/[a-z0-9-]+) -->$/gm;
const CLIP_FIELDS = ["id", "alt", "seconds", "base"];

export const STATUS_PAGE = "docs/design/eml/status.md";
const AREA_TITLES = { language: "EML", mcad: "MCAD", ecad: "ECAD", tooling: "Tools" };

/** The Feature status page, generated from the ledger: one heading per pending feature, its id. */
export function designStatusPage(ledger) {
    const lines = [
        "---",
        "description: Design features that the RunMat design docs describe and the current release does not include yet, with what each needs to ship. Generated from the design feature ledger.",
        "keywords: [feature status, roadmap, not yet released, RunMat MCAD, RunMat ECAD]",
        "---",
        "# Feature status",
        "",
        "The docs describe Engineering Model Language (EML) and the MCAD and ECAD features as they are meant to work. Where the docs describe a feature the current release does not include yet, a “Not yet released” badge marks it, and its Status link leads here. Each entry below says what the feature needs before the mark comes off.",
        "",
    ];
    for (const area of Object.keys(AREA_TITLES)) {
        const rows = ledger.capabilities.filter(row => row.area === area && row.status === "pending");
        if (!rows.length) continue;
        lines.push("", `## ${AREA_TITLES[area]}`);
        for (const row of rows) lines.push("", `### ${row.id}`, "", `**${mdxText(row.title)}.** ${mdxText(row.acceptance)}`);
    }
    return lines.join("\n") + "\n";
}

/** Ledger prose as MDX-safe Markdown: `<`, `>`, `{` and `}` outside code spans become entities, so a
 * placeholder such as `part = <name>` renders as text instead of being read as JSX. */
export function mdxText(text) {
    return text.split(/(`[^`]*`)/).map((piece, index) => index % 2 ? piece
        : piece.replace(/[<>{}]/g, ch => ({ "<": "&lt;", ">": "&gt;", "{": "&#123;", "}": "&#125;" })[ch])).join("");
}

/** The `.fea` file-kind pages sit under /docs/eml but come from the simulation docs, not the design manual. */
const FEA_FILE_ROUTE = "/docs/eml/files/fea";
const isDesignRoute = route => !(route === FEA_FILE_ROUTE || route.startsWith(FEA_FILE_ROUTE + "/"))
    && DESIGN_PREFIXES.some(prefix => route === prefix || route.startsWith(prefix + "/"));

/** Every problem with the design docs, as { file, line, rule, message }. Empty when the tree is clean. */
export function designDocsProblems(source) {
    const problems = [];
    const problem = (file, line, rule, message) => problems.push({ file, line, rule, message });
    const { manual, ledger } = loadDesign(source);
    const root = join(source, DESIGN_ROOT);
    const routes = new Map();
    const ids = new Set();
    for (const topic of manual.topics) {
        if (ids.has(topic.id)) problem("docs/design/manual.json", 0, "duplicate-id", `topic id \`${topic.id}\` appears twice`);
        ids.add(topic.id);
        if (routes.has(topic.route)) problem("docs/design/manual.json", 0, "duplicate-route", `route \`${topic.route}\` appears twice`);
        routes.set(topic.route, topic);
        if (!isDesignRoute(topic.route)) problem("docs/design/manual.json", 0, "route-prefix", `\`${topic.route}\` is outside ${DESIGN_PREFIXES.join(", ")}`);
        if (!existsSync(join(source, topic.narrative))) problem("docs/design/manual.json", 0, "narrative-missing", `\`${topic.id}\`: ${topic.narrative} does not exist`);
    }
    // Groups are contiguous, so the tab's sections read in the manual's order.
    const groups = manual.topics.map(topic => topic.group);
    for (const [index, group] of groups.entries())
        if (index > 0 && group !== groups[index - 1] && groups.slice(0, index).includes(group))
            problem("docs/design/manual.json", 0, "group-order", `group \`${group}\` is split; keep a group's topics together`);
    const narratives = new Set(manual.topics.map(topic => topic.narrative));
    const pending = new Map(ledger.capabilities.map(row => [row.id, row]));
    // The EML pages also flag `.fea` features, whose rows live in docs/simulation/ledger.json (docs-lint checks those).
    const simulationLedger = join(source, "docs/simulation/ledger.json");
    const simulationPending = new Set(existsSync(simulationLedger) ? readJson(simulationLedger).capabilities.filter(row => row.status === "pending").map(row => row.id) : []);
    const flagged = new Set();
    const clips = new Map();
    for (const clip of loadDesign(source).clips.clips) {
        for (const field of CLIP_FIELDS) if (clip[field] === undefined || clip[field] === "") problem("docs/design/clips.json", 0, "clip-field", `clip \`${clip.id ?? "?"}\` needs \`${field}\``);
        if (clips.has(clip.id)) problem("docs/design/clips.json", 0, "duplicate-clip", `clip \`${clip.id}\` appears twice`);
        clips.set(clip.id, clip);
    }
    for (const file of markdownFiles(root, { skip: [] })) {
        const path = `${DESIGN_ROOT}/${file}`;
        if (!narratives.has(path)) problem(path, 1, "page-unlisted", "the page is in no manual topic");
        const text = readText(join(root, file));
        const { data, bodyLine } = parseFrontMatter(text);
        if (!data?.description) problem(path, 1, "front-matter", "front matter needs a `description`");
        if (!headings(text).some(heading => heading.depth === 1)) problem(path, bodyLine, "title", "the page needs a `# Title` heading");
        for (const block of fencedBlocks(text)) {
            if (block.language === "rust" || block.language === "rs") problem(path, block.line, "fence-rust", "design docs show the language, never Rust");
            else if (!DESIGN_LANGUAGES.includes(block.language) && !OTHER_LANGUAGES.includes(block.language))
                problem(path, block.line, "fence-language", `unknown fence language \`${block.language || "(none)"}\`; use ${[...DESIGN_LANGUAGES, ...OTHER_LANGUAGES].join(", ")}`);
            for (const key of Object.keys(block.attributes))
                if (!FENCE_ATTRIBUTES.includes(key)) problem(path, block.line, "fence-attribute", `unknown fence attribute \`${key}\``);
            if (typeof block.attributes.pending === "string") flagged.add(block.attributes.pending);
            if (typeof block.attributes.pending === "string" && pending.get(block.attributes.pending)?.status !== "pending" && !simulationPending.has(block.attributes.pending))
                problem(path, block.line, "pending-unknown", `\`${block.attributes.pending}\` is not a pending row of docs/design/ledger.json`);
        }
        for (const link of links(text)) {
            const flag = link.target.match(/^pending:(.+)$/);
            if (flag) {
                flagged.add(flag[1]);
                if (link.text !== "not yet in the current release") problem(path, link.line, "pending-text", "a pending flag reads exactly `not yet in the current release`");
                if (pending.get(flag[1])?.status !== "pending" && !simulationPending.has(flag[1])) problem(path, link.line, "pending-unknown", `\`${flag[1]}\` is not a pending row of docs/design/ledger.json or docs/simulation/ledger.json`);
                continue;
            }
            if (/^(https?:|mailto:|#)/.test(link.target)) continue;
            if (!link.target.startsWith("/docs/")) { problem(path, link.line, "link-form", `\`${link.target}\`: link docs pages by route (/docs/...)`); continue; }
            const [route, anchor] = link.target.split("#");
            if (!isDesignRoute(route)) continue;
            const topic = routes.get(route);
            if (!topic) { problem(path, link.line, "link-missing", `\`${route}\` is no design docs route`); continue; }
            if (anchor && existsSync(join(source, topic.narrative)) && !headings(readText(join(source, topic.narrative))).some(heading => heading.anchor === anchor))
                problem(path, link.line, "link-anchor", `\`${link.target}\`: ${topic.narrative} has no heading #${anchor}`);
        }
        for (const match of text.matchAll(CLIP_MARKER))
            if (!clips.has(match[1])) problem(path, text.slice(0, match.index).split("\n").length, "clip-unknown", `\`${match[1]}\` is no clip in docs/design/clips.json`);
        for (const { line, text: prose } of proseLines(text))
            if (/\bnot yet in the current release\b/.test(prose) && !/\]\(pending:/.test(prose))
                problem(path, line, "pending-form", "write the flag as a link: [not yet in the current release](pending:<id>)");
    }
    for (const path of staleEmlReferencePages(source))
        problem(path, 1, "generated-stale", "regenerate it from the compiler registries: node scripts/docs/eml-reference.mjs --write");
    if (!existsSync(join(source, STATUS_PAGE)) || readText(join(source, STATUS_PAGE)) !== designStatusPage(ledger))
        problem(STATUS_PAGE, 1, "status-stale", "regenerate it from the ledger: node scripts/docs/design.mjs --write-status");
    for (const row of ledger.capabilities) {
        if (row.status === "pending" && !flagged.has(row.id)) problem("docs/design/ledger.json", 0, "pending-unreferenced", `\`${row.id}\` is flagged by no page`);
        if (row.status === "release" && !row.landed_in) problem("docs/design/ledger.json", 0, "landed-in", `\`${row.id}\` is released; set landed_in`);
        if (row.status === "release" && flagged.has(row.id)) problem("docs/design/ledger.json", 0, "pending-landed", `\`${row.id}\` has landed; remove its flags`);
    }
    return problems;
}

/** Writes design/manual.json, design/ledger.json and design/clips.json and copies each page to documents/. */
export function collectDesign(source, output, validate) {
    if (!hasDesignDocs(source)) return;
    const { manual, ledger } = loadDesign(source);
    validate("design-manual", manual);
    validate("design-ledger", ledger);
    const problems = designDocsProblems(source);
    if (problems.length)
        throw new Error(`Design docs: ${problems.map(p => `${p.file}:${p.line} ${p.rule}: ${p.message}`).join("; ")}`);
    for (const topic of manual.topics) copyInput(source, output, topic.narrative, "documents/" + topic.narrative);
    mkdirSync(join(output, "design"), { recursive: true });
    writeFileSync(join(output, "design/manual.json"), JSON.stringify(manual, null, 2) + "\n");
    writeFileSync(join(output, "design/ledger.json"), JSON.stringify(ledger, null, 2) + "\n");
    writeFileSync(join(output, "design/clips.json"), JSON.stringify(loadDesign(source).clips, null, 2) + "\n");
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const source = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
    if (process.argv.includes("--write-status")) writeFileSync(join(source, STATUS_PAGE), designStatusPage(loadDesign(source).ledger));
    const problems = designDocsProblems(source);
    for (const p of problems) console.log(`${p.file}:${p.line}: ${p.rule}: ${p.message}`);
    console.log(`design docs: ${loadDesign(source).manual.topics.length} pages, ${problems.length} problems`);
    process.exit(problems.length ? 1 : 0);
}
