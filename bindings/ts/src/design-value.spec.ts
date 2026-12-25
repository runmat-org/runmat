import { describe, expect, it, vi } from 'vitest';
import { computeNativeDesignValue } from './design-value.js';

describe('design values', () => {
  const request = { root: '/', sources: [['/cams/lift.m', 'function y = lift(x)\ny = x;\nend\n']] as const, function: 'lift', arguments: [1] };

  it('returns the elements of the result', async () => {
    const native = { computeDesignValue: vi.fn(async () => new Float64Array([1, 2])) };
    expect(await computeNativeDesignValue(native, request)).toEqual([1, 2]);
    expect(native.computeDesignValue).toHaveBeenCalledWith(request);
  });

  it('says when the module is older than the page', async () => {
    await expect(computeNativeDesignValue({}, request)).rejects.toThrow('cannot compute design values');
  });
});
