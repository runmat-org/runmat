/** One call of a design value's `.m` function. */
export interface DesignValueRequest {
  /** The project's folder. The function reads the files below it and no others. */
  root: string;
  /** `[path, text]` of the function's file, then of the ones it uses. */
  sources: readonly (readonly [string, string])[];
  function: string;
  arguments: readonly number[];
}

/** What a call gave: its result's elements, or the function's error. */
export interface DesignValueAnswer {
  values?: number[];
  error?: string;
  /**
   * The project's files the call read or looked for, as paths from its folder: `/data/lift.csv` for
   * a file, found or not, and `/data/` for a folder it listed. Compute the call again once one of
   * them changes, appears or disappears.
   */
  reads: string[];
}

export interface DesignValueNativeExports {
  computeDesignValue?: (request: DesignValueRequest) => Promise<DesignValueAnswer>;
}

/** Runs the call in a session that calculates and reads the project's files. */
export async function computeNativeDesignValue(native: DesignValueNativeExports, request: DesignValueRequest): Promise<DesignValueAnswer> {
  if (typeof native.computeDesignValue !== 'function') {
    throw new Error('The loaded RunMat module cannot compute design values; rebuild the browser runtime assets.');
  }
  return native.computeDesignValue(request);
}
