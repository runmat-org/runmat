#!/usr/bin/env node
// Exercise the transport validators against the canonical generated wire union.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ts = require('typescript');
const contracts = fs.readFileSync(path.resolve(__dirname, '../src/generated/fea-workspace-contracts.ts'), 'utf8');
const constants = Object.fromEntries([...contracts.matchAll(/export const (\w+) = (\d+);/g)].map((match) => [match[1], Number(match[2])]));
function loadValidator(file, imports = {}) {
  const source = fs.readFileSync(path.resolve(__dirname, '../src/fs', file), 'utf8');
  const emitted = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 } }).outputText;
  const exports = {};
  vm.runInNewContext(emitted, {
    exports, TextEncoder, TextDecoder, Uint8Array, DataView,
    require: (name) => {
      if (name === '../generated/fea-workspace-contracts.js') return constants;
      return Object.hasOwn(imports, name) ? imports[name] : require(name);
    },
  });
  return exports;
}
const checked = loadValidator('workspace-contracts.ts');
const { streamedWorkspaceSchemas: streamed } = loadValidator('workspace-streamed-contracts.ts', {
  './workspace-contracts.js': checked,
});
const receipt = { id: Array(16).fill(1), revision: Array(32).fill(2) };
const outcomes = [
  ...['published', 'committed_pending_recovery', 'durability_indeterminate'].map((type) => ({ type, receipt })),
  { type: 'conflict', current: receipt.revision }, { type: 'id_reused' },
];
const declared = [...contracts.slice(contracts.indexOf('export type WorkspacePublicationOutcome ='), contracts.indexOf('export interface WorkspacePublicationReceipt')).matchAll(/type: "([^"]+)"/g)].map((match) => match[1]);
assert.deepEqual(outcomes.map((value) => value.type).sort(), declared.sort(), 'Every canonical publication outcome must be covered');
for (const value of outcomes) assert.ok(checked.workspacePublicationOutcomeSchema.safeParse(value).success, value.type);
for (const value of [
  { type: 'published', receipt: { ...receipt, id: [1] } },
  { type: 'durability_indeterminate' }, { type: 'unknown' },
  { type: 'published', receipt, extra: true },
]) assert.equal(checked.workspacePublicationOutcomeSchema.safeParse(value).success, false);
// A streamed manifest describes content without loading it into a control frame.
const content = { size: constants.MAX_WORKSPACE_PUBLICATION_BYTES + 1, sha256: receipt.revision };
const entry = { path: 'model.fea', version: 'original', content, readonly: false };
const manifest = (entries) => ({ type: 'page', page: { revision: receipt.revision, entries, next: null } });
assert.ok(streamed.manifestOutcome.safeParse(manifest([entry])).success);
for (const invalid of [
  { ...entry, bytes: [1, 2] },
  { ...entry, content: { ...content, sha256: Array(32).fill(256) } },
  { ...entry, content: { ...content, size: Number.MAX_SAFE_INTEGER + 1 } },
  { ...entry, path: '../model.fea' },
]) assert.equal(streamed.manifestOutcome.safeParse(manifest([invalid])).success, false);
assert.equal(streamed.manifestOutcome.safeParse(manifest(Array(constants.MAX_WORKSPACE_PAGE_ENTRIES + 1).fill(entry))).success, false);
const write = { type: 'write', path: entry.path, upload: { stage_id: 'staged-content', content } };
const append = (edits) => ({ id: receipt.id, start: 0, edits });
assert.ok(streamed.append.safeParse(append([write])).success);
assert.equal(streamed.append.safeParse(append([{ type: 'write', path: entry.path, bytes: [1, 2] }])).success, false);
const contractFile = ts.createSourceFile('fea-workspace-contracts.ts', contracts, ts.ScriptTarget.Latest, true);
const fields = (name) => {
  const declaration = contractFile.statements.find((item) => ts.isInterfaceDeclaration(item) && item.name.text === name);
  assert.ok(declaration, name);
  return Object.fromEntries(declaration.members.map((member) => [member.name.getText(), member.type.getText()]));
};
assert.deepEqual(fields('WorkspaceManifestEntry'), {
  path: 'string', version: 'string', content: 'WorkspaceContentIdentity', readonly: 'boolean',
});
assert.deepEqual(fields('StagedWorkspaceContent'), {
  stage_id: 'string', content: 'WorkspaceContentIdentity',
});
assert.deepEqual(fields('WorkspaceContentIdentity'), {
  size: 'WireU64', sha256: 'WorkspaceContentDigest',
});
assert.equal(fields('WorkspacePublicationAppend').start, 'WireU64');
assert.equal(fields('WorkspacePublicationFinish').edit_count, 'WireU64');
assert.deepEqual(fields('WorkspaceContentReadGrant'), { download_url: 'string | null' });
assert.deepEqual(fields('WorkspaceContentUploadChunk'), {
  session_id: 'string', index: 'WireU64', offset: 'WireU64', content: 'WorkspaceContentIdentity',
});
assert.equal(fields('WorkspaceContentUploadTarget').headers, 'WorkspaceContentUploadHeader[]');
console.log('FEA workspace contracts: publication receipts, bounded manifest pages, and staged writes pass.');
