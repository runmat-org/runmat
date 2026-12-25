import { describe, expect, it, vi } from 'vitest';
import { computeNativeDesignValue } from './design-value.js';

describe('design values', () => {
  const request = { root: '/', sources: [['/cams/lift.m', 'function y = lift(x)\ny = x;\nend\n']] as const, function: 'lift', arguments: [1] };

  it('returns the elements of the result and the files it came from', async () => {
    const answer = { values: [1, 2], reads: ['/data/lift.csv'] };
    const native = { computeDesignValue: vi.fn(async () => answer) };
    expect(await computeNativeDesignValue(native, request)).toEqual(answer);
    expect(native.computeDesignValue).toHaveBeenCalledWith(request);
  });

  it('says when the module is older than the page', async () => {
    await expect(computeNativeDesignValue({}, request)).rejects.toThrow('cannot compute design values');
  });
});
