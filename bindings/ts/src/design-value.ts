/** One call of a design value's `.m` function. */
export interface DesignValueRequest {
  /** The project's folder. The function reads the files below it and no others. */
  root: string;
  /** `[path, text]` of the function's file, then of the ones it uses. */
  sources: readonly (readonly [string, string])[];
  function: string;
  arguments: readonly number[];
}

export interface DesignValueNativeExports {
  computeDesignValue?: (request: DesignValueRequest) => Promise<Float64Array>;
}

/** Runs the call in a session that calculates and reads the project's files, and returns the result's elements. */
export async function computeNativeDesignValue(native: DesignValueNativeExports, request: DesignValueRequest): Promise<number[]> {
  if (typeof native.computeDesignValue !== 'function') {
    throw new Error('The loaded RunMat module cannot compute design values; rebuild the browser runtime assets.');
  }
  return Array.from(await native.computeDesignValue(request));
}
