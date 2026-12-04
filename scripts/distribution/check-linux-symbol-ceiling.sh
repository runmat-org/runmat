#!/usr/bin/env bash
# Check that Linux release products need no newer glibc or libstdc++ than
# Enterprise Linux 9 provides (glibc 2.34, GCC 11: GLIBCXX_3.4.29, CXXABI_1.3.13).
#
# Usage: check-linux-symbol-ceiling.sh FILE...
# A FILE ending in .zip is an AOT runtime pack; its ELF members and archive
# objects are checked too. Override the ceilings with RUNMAT_LINUX_GLIBC_CEILING,
# RUNMAT_LINUX_GLIBCXX_CEILING and RUNMAT_LINUX_CXXABI_CEILING.
set -euo pipefail
glibc_max=${RUNMAT_LINUX_GLIBC_CEILING:-2.34}
glibcxx_max=${RUNMAT_LINUX_GLIBCXX_CEILING:-3.4.29}
cxxabi_max=${RUNMAT_LINUX_CXXABI_CEILING:-1.3.13}
(($#)) || { echo "usage: $0 FILE..." >&2; exit 2; }
command -v readelf >/dev/null || { echo "readelf (binutils) is required" >&2; exit 2; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
newest() { LC_ALL=C sort -V | tail -n 1; }
status=0
check_elf() {
  local file=$1 label=$2 versions family max found
  # Undefined (imported) versioned symbols name the versions the loader must supply.
  versions=$(LC_ALL=C readelf -W --dyn-syms "$file" 2>/dev/null | awk '$7 == "UND" { print $8 }' |
    sed -n 's/.*@\{1,2\}\(\(GLIBC\|GLIBCXX\|CXXABI\)_[0-9.]*\).*/\1/p' | sort -u)
  # Archive members and relocatable objects carry versions in symbol names.
  if [[ -z $versions ]]; then
    versions=$(LC_ALL=C readelf -W -s "$file" 2>/dev/null | awk '$7 == "UND" { print $8 }' |
      sed -n 's/.*@\{1,2\}\(\(GLIBC\|GLIBCXX\|CXXABI\)_[0-9.]*\).*/\1/p' | sort -u)
  fi
  for family in GLIBC GLIBCXX CXXABI; do
    case $family in GLIBC) max=$glibc_max ;; GLIBCXX) max=$glibcxx_max ;; CXXABI) max=$cxxabi_max ;; esac
    found=$(printf '%s\n' "$versions" | sed -n "s/^${family}_//p" | newest)
    [[ -n $found ]] || continue
    if [[ $(printf '%s\n%s\n' "$found" "$max" | newest) != "$max" ]]; then
      printf 'FAIL %s: needs %s_%s, ceiling %s_%s\n' "$label" "$family" "$found" "$family" "$max" >&2
      status=1
    else
      printf 'ok   %s: newest %s_%s (ceiling %s)\n' "$label" "$family" "$found" "$max"
    fi
  done
}
for file in "$@"; do
  [[ -f $file ]] || { echo "missing $file" >&2; exit 2; }
  case $file in
    *.zip)
      dir=$work/$(basename "$file").d
      mkdir -p "$dir"
      python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$file" "$dir"
      while IFS= read -r -d '' member; do
        if [[ $(head -c 4 "$member" | od -An -tx1 | tr -d ' ') == 7f454c46 || $(head -c 8 "$member") == '!<arch>'* ]]; then
          check_elf "$member" "$(basename "$file"):${member#"$dir"/}"
        fi
      done < <(find "$dir" -type f -print0)
      ;;
    *) check_elf "$file" "$(basename "$file")" ;;
  esac
done
exit "$status"
