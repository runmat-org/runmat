#!/usr/bin/env bash
set -euo pipefail

VCPKG_REF="${RUNMAT_VCPKG_REF:-2026.06.01}"
VCPKG_ROOT="${RUNMAT_VCPKG_ROOT:-${HOME}/vcpkg-runmat}"
VCPKG_TRIPLET="${RUNMAT_VCPKG_TRIPLET:-x64-linux-runmat-dynamic-release}"
VCPKG_MARKER="${VCPKG_ROOT}/.runmat-vcpkg-ref"
LOCK_FILE="${VCPKG_ROOT}.flock"
OVERLAY_TRIPLETS="${VCPKG_ROOT}/triplets/runmat"
REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OVERLAY_PORTS="${REPOSITORY_ROOT}/infra/vcpkg-linux-ports"
# The pinned opencascade port (infra/OCCT_VERSION); shared with the Windows installer.
OCCT_OVERLAY_PORT="${REPOSITORY_ROOT}/infra/vcpkg-ports/opencascade"
PINNED_OCCT_VERSION="$(tr -d '[:space:]' < "${REPOSITORY_ROOT}/infra/OCCT_VERSION")"

mkdir -p "$(dirname "${VCPKG_ROOT}")"

# flock releases the lock when this process exits, however it exits, so a
# cancelled job or a VM reset cannot leave the lock held for later jobs.
exec 9>"${LOCK_FILE}"
if ! flock -w 3600 9; then
  echo "Timed out waiting for vcpkg provisioning lock at ${LOCK_FILE}" >&2
  exit 1
fi

if [[ -d "${VCPKG_ROOT}" ]]; then
  current_ref=""
  if [[ -f "${VCPKG_MARKER}" ]]; then
    current_ref="$(cat "${VCPKG_MARKER}")"
  fi
  if [[ "${current_ref}" != "${VCPKG_REF}" || ! -x "${VCPKG_ROOT}/vcpkg" ]]; then
    echo "Replacing stale vcpkg root at ${VCPKG_ROOT} with pinned ref ${VCPKG_REF}"
    rm -rf "${VCPKG_ROOT}"
  fi
fi

if [[ ! -x "${VCPKG_ROOT}/vcpkg" ]]; then
  echo "Cloning vcpkg ${VCPKG_REF} into ${VCPKG_ROOT}"
  git clone --depth 1 --branch "${VCPKG_REF}" https://github.com/microsoft/vcpkg.git "${VCPKG_ROOT}"
  if ! "${VCPKG_ROOT}/bootstrap-vcpkg.sh" -disableMetrics; then
    echo "Direct vcpkg bootstrap failed; retrieving the pinned tool through GitHub's asset API"
    node "${REPOSITORY_ROOT}/infra/scripts/bootstrap-vcpkg-tool.mjs" "${VCPKG_ROOT}"
  fi
  echo "${VCPKG_REF}" > "${VCPKG_MARKER}"
fi

mkdir -p "${OVERLAY_TRIPLETS}"
if [[ "${VCPKG_TRIPLET}" == "x64-linux-runmat-dynamic-release" ]]; then
  cat > "${OVERLAY_TRIPLETS}/${VCPKG_TRIPLET}.cmake" <<'EOF'
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE dynamic)
set(VCPKG_BUILD_TYPE release)
EOF
fi

PREFIX="${VCPKG_ROOT}/installed/${VCPKG_TRIPLET}"
INCLUDE_DIR="${PREFIX}/include/opencascade"
LIB_DIR="${PREFIX}/lib"

if [[ -z "${X_VCPKG_ASSET_SOURCES:-}" ]] && command -v node >/dev/null && command -v gh >/dev/null; then
  asset_source="$(node "${REPOSITORY_ROOT}/infra/scripts/github-release-asset-cache.mjs" --config)"
  export X_VCPKG_ASSET_SOURCES="${asset_source}"
  export VCPKG_KEEP_ENV_VARS="${VCPKG_KEEP_ENV_VARS:+${VCPKG_KEEP_ENV_VARS};}GH_TOKEN"
fi

has_occt() {
  [[ -d "${INCLUDE_DIR}" ]] &&
    [[ -e "${LIB_DIR}/libTKBRep.so" ]] &&
    [[ -e "${LIB_DIR}/libTKSTEP.so" || -e "${LIB_DIR}/libTKDESTEP.so" ]] &&
    [[ -e "${LIB_DIR}/libTKIGES.so" || -e "${LIB_DIR}/libTKDEIGES.so" || -e "${LIB_DIR}/libTKXDEIGES.so" ]]
}

occt_header_version() {
  local header="${INCLUDE_DIR}/Standard_Version.hxx"
  [[ -f "${header}" ]] || return 0
  sed -nE 's/^[[:space:]]*#[[:space:]]*define[[:space:]]+OCC_VERSION_COMPLETE[[:space:]]+"([^"]+)".*/\1/p' "${header}" | head -n 1
}

# A restored cache or a runner's persistent vcpkg root can hold another OpenCASCADE: replace it.
installed_version="$(occt_header_version)"
if [[ -n "${installed_version}" && "${installed_version}" != "${PINNED_OCCT_VERSION}" ]]; then
  echo "vcpkg root holds OpenCASCADE ${installed_version}; replacing it with the pinned ${PINNED_OCCT_VERSION}"
  "${VCPKG_ROOT}/vcpkg" remove "opencascade:${VCPKG_TRIPLET}" --recurse \
    --overlay-triplets="${OVERLAY_TRIPLETS}" --overlay-ports="${OVERLAY_PORTS}" --overlay-ports="${OCCT_OVERLAY_PORT}"
fi

if ! has_occt; then
  echo "Installing OpenCASCADE ${PINNED_OCCT_VERSION} via vcpkg (${VCPKG_TRIPLET})"
  "${VCPKG_ROOT}/vcpkg" install "opencascade:${VCPKG_TRIPLET}" \
    --overlay-triplets="${OVERLAY_TRIPLETS}" --overlay-ports="${OVERLAY_PORTS}" --overlay-ports="${OCCT_OVERLAY_PORT}"
fi

if ! has_occt; then
  echo "Pinned vcpkg OpenCASCADE install is missing expected headers or libraries under ${PREFIX}" >&2
  exit 1
fi

installed_version="$(occt_header_version)"
if [[ "${installed_version}" != "${PINNED_OCCT_VERSION}" ]]; then
  echo "OpenCASCADE in ${PREFIX} is ${installed_version:-unknown}; RunMat pins ${PINNED_OCCT_VERSION} (infra/OCCT_VERSION)" >&2
  exit 1
fi

echo "Using pinned OpenCASCADE ${installed_version} from ${PREFIX}"

if [[ -n "${GITHUB_ENV:-}" ]]; then
  {
    echo "VCPKG_ROOT=${VCPKG_ROOT}"
    echo "VCPKG_DEFAULT_TRIPLET=${VCPKG_TRIPLET}"
    echo "VCPKGRS_TRIPLET=${VCPKG_TRIPLET}"
    echo "RUNMAT_OCCT_ROOT=${PREFIX}"
    echo "RUNMAT_OCCT_INCLUDE_DIR=${INCLUDE_DIR}"
    echo "RUNMAT_OCCT_LIB_DIR=${LIB_DIR}"
    echo "RUNMAT_OCCT_BIN_DIR=${PREFIX}/bin"
    echo "RUNMAT_OCCT_LINK_MODE=dylib"
    echo "LD_LIBRARY_PATH=${LIB_DIR}:${LD_LIBRARY_PATH:-}"
  } >> "${GITHUB_ENV}"
fi

if [[ -n "${GITHUB_PATH:-}" ]]; then
  echo "${PREFIX}/bin" >> "${GITHUB_PATH}"
fi
