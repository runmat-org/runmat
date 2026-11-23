// node --test scripts/fea/convert-074.test.mjs
import assert from 'node:assert/strict';
import test from 'node:test';
import { convertFeaSource, convertMarkdown } from './convert-074.mjs';

test('`none` settings take their named words', () => {
  const { text, rules } = convertFeaSource([
    'model m {',
    '    response_spectrum x {',
    '        truncation_correction = none',
    '    }',
    '}',
    'study s {',
    '    analysis a {',
    '        structural modal_harmonic { basis = analysis.m.state.basis, static_correction=none }',
    '    }',
    '    output h = history(x) {',
    '        compression = none',
    '    }',
    '}',
  ].join('\n'));
  assert.match(text, /truncation_correction = off\n/);
  assert.match(text, /static_correction=off \}/);
  assert.match(text, /compression = uncompressed\n/);
  assert.deepEqual(rules, ['none_words']);
});

test('other settings, comments, strings and longer words stay', () => {
  const source = [
    'compression = lossless',
    'static_correction = applied_loads',
    'name = none',
    'label = "compression = none"',
    'compression = none_of_these',
    '// compression = none stays in a comment',
    'compression = none // the old word',
  ].join('\n');
  const { text } = convertFeaSource(source);
  const lines = text.split('\n');
  assert.deepEqual(lines.slice(0, 6), source.split('\n').slice(0, 6));
  assert.equal(lines[6], 'compression = uncompressed // the old word');
});

test('Markdown converts `fea` code blocks only', () => {
  const page = [
    'Write `compression = none` in prose and it stays.',
    '',
    '```fea',
    'compression = none',
    '```',
    '',
    '```part',
    'compression = none',
    '```',
  ].join('\n');
  const text = convertMarkdown(page);
  assert.match(text, /^Write `compression = none` in prose/);
  assert.match(text, /```fea\ncompression = uncompressed\n```/);
  assert.match(text, /```part\ncompression = none\n```/);
});
