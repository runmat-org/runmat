// Preserve the ordinary Linux compiler witness's system HDF5 setup. A
// bundled-HDF5 witness must compile and run without development-path hints.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { delimiter } from "node:path";

export function configureLinuxHdf5LinkerEnvironment(environment, bundled) {
  if (bundled) {
    assert.equal(process.platform, "linux", "Bundled HDF5 acceptance runs on Linux");
    for (const key of ["LIBRARY_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "LD_RUN_PATH"]) {
      delete environment[key];
    }
  } else if (process.platform === "linux") {
    const query = spawnSync("pkg-config", ["--libs-only-L", "hdf5"], { encoding: "utf8", timeout: 10000 });
    assert.equal(query.status, 0, query.stderr);
    const paths = query.stdout.trim().split(/\s+/).filter(flag => flag.startsWith("-L")).map(flag => flag.slice(2));
    assert(paths.length && paths.every(path => existsSync(path)), "HDF5 development linker directories are required");
    environment.LIBRARY_PATH = [...paths, environment.LIBRARY_PATH].filter(Boolean).join(delimiter);
  }
}
