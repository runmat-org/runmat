#!/usr/bin/env bash
# Build the Linux x86-64 release CLI and its matching AOT runtime pack inside
# an Enterprise Linux 9 container (glibc 2.34) with bundled HDF5, then check
# the glibc and libstdc++ symbol-version ceilings of the products.
#
# Usage: scripts/distribution/build-linux-release-el9.sh [extra build args...]
# Environment:
#   RUNMAT_CONTAINER_ENGINE  container command: docker (default), podman or "sudo podman"
#   RUNMAT_EL9_BASE_IMAGE    base image for infra/docker/linux-release-el9.Dockerfile
#   RUNMAT_EL9_CARGO_HOME    persistent Cargo registry/cache (default ~/.cache/runmat-el9-cargo)
#   CARGO_TARGET_DIR         target directory (default ./target); it is mounted at the same path
#   RUNMAT_EL9_TARGET_DIR    the container's own Cargo target directory
#                            (default $CARGO_TARGET_DIR/el9-container)
#   RUNMAT_CONTAINER_USER    uid:gid inside the container (default: the invoking user)
#   CARGO_BUILD_JOBS, RUNMAT_TELEMETRY_KEY  passed through when set
# The container compiles in RUNMAT_EL9_TARGET_DIR, apart from host builds. A host
# build in the same directory leaves build-script products (for example the
# libffi-sys static library) compiled against the host glibc; reusing them in the
# EL9 link fails with undefined symbols such as __isoc23_sscanf. The script then
# copies the products to where scripts/build-runmat-with-aot-runtime.sh puts them:
#   $CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/{runmat,runmat-aot-runtime.zip,...}
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
read -r -a engine <<<"${RUNMAT_CONTAINER_ENGINE:-docker}"
base_image=${RUNMAT_EL9_BASE_IMAGE:-docker.io/library/almalinux:9.7}
dockerfile=$repo/infra/docker/linux-release-el9.Dockerfile
target_triple=x86_64-unknown-linux-gnu
target_dir=${CARGO_TARGET_DIR:-$repo/target}
mkdir -p "$target_dir"
target_dir=$(cd "$target_dir" && pwd -P)
el9_target_dir=${RUNMAT_EL9_TARGET_DIR:-$target_dir/el9-container}
mkdir -p "$el9_target_dir"
el9_target_dir=$(cd "$el9_target_dir" && pwd -P)
cargo_home=${RUNMAT_EL9_CARGO_HOME:-$HOME/.cache/runmat-el9-cargo}
mkdir -p "$cargo_home"
cargo_home=$(cd "$cargo_home" && pwd -P)
toolchain=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$repo/rust-toolchain.toml")
[[ -n $toolchain ]] || { echo "rust-toolchain.toml names no channel" >&2; exit 2; }

# Tag the image by its inputs so a changed recipe never reuses a stale image.
recipe_id=$(printf '%s\n%s\n' "$base_image" "$toolchain" | cat - "$dockerfile" | sha256sum | cut -c1-16)
image=runmat-linux-release-el9:$recipe_id
if ! "${engine[@]}" image inspect "$image" >/dev/null 2>&1; then
  "${engine[@]}" build --pull -t "$image" --build-arg "BASE_IMAGE=$base_image" \
    --build-arg "RUST_TOOLCHAIN=$toolchain" -f "$dockerfile" "$repo/infra/docker"
fi

pass_env=()
for name in CARGO_BUILD_JOBS RUNMAT_TELEMETRY_KEY CARGO_TERM_COLOR; do
  if [[ -n ${!name:-} ]]; then pass_env+=(-e "$name"); fi
done
# Keep build products owned by the invoking user.
user_args=(--user "${RUNMAT_CONTAINER_USER:-$(id -u):$(id -g)}")
# On a GCP runner slot the checkout is at /ci/w only inside the slot's mount
# namespace (infra/ci-runners: BindPaths=/ci/work/<slot>/w:/ci/w); the container
# engine runs outside it, so mount the slot's host path at the same path.
mount_source=$repo
if [[ -n ${CI_SLOT:-} && $repo == /ci/w/* && -d /ci/work/$CI_SLOT/w${repo#/ci/w} ]]; then
  mount_source=/ci/work/$CI_SLOT/w${repo#/ci/w}
fi
volumes=(-v "$mount_source:$repo" -v "$cargo_home:/cargo-home")
case $target_dir in
  "$repo"|"$repo"/*) ;;
  *) volumes+=(-v "$target_dir:$target_dir") ;;
esac
case $el9_target_dir in
  "$repo"|"$repo"/*|"$target_dir"|"$target_dir"/*) ;;
  *) volumes+=(-v "$el9_target_dir:$el9_target_dir") ;;
esac

"${engine[@]}" run --rm --init --security-opt label=disable "${user_args[@]}" "${volumes[@]}" -w "$repo" \
  -e HOME=/tmp -e CARGO_HOME=/cargo-home -e CARGO_TARGET_DIR="$el9_target_dir" \
  -e CARGO_INCREMENTAL=0 -e CARGO_PROFILE_RELEASE_STRIP=symbols \
  -e RUNMAT_BUILD_TARGET="$target_triple" -e RUNMAT_OCCT_LINK_MODE=static \
  -e RUNMAT_LINUX_HDF5_MODE=bundled -e OPENSSL_NO_PKG_CONFIG=0 -e OPENSSL_STATIC=0 \
  "${pass_env[@]}" "$image" \
  bash -euo pipefail -c '
    git config --global --add safe.directory "$PWD" 2>/dev/null || true
    printf "build environment: %s, %s\n" "$(. /etc/os-release && echo "$PRETTY_NAME")" "$(ldd --version | head -n 1)"
    bash scripts/build-runmat-with-aot-runtime.sh --locked --release \
      --target "$RUNMAT_BUILD_TARGET" --bin runmat --features blas-lapack,occt-native "$@"
  ' build "$@"

built=$el9_target_dir/$target_triple/release
out=$target_dir/$target_triple/release
mkdir -p "$out"
find "$built" -maxdepth 1 -type f -exec cp -p {} "$out/" \;
bash "$repo/scripts/distribution/check-linux-symbol-ceiling.sh" \
  "$out/runmat" "$out/runmat-aot-runtime.zip"
