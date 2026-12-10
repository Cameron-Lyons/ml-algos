#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if ! command -v clang-tidy-23 >/dev/null 2>&1; then
  cat >&2 <<'EOF'
clang-tidy-23 is required (CI installs LLVM 23).
Install clang-tidy-23, then re-run: ./scripts/check_clang_tidy.sh
Do not fall back to an unversioned clang-tidy; older majors disagree with CI.
EOF
  exit 1
fi

extra_args=(
  -std=c++26
  -stdlib=libc++
  -I.
  -Wall
  -Wextra
  -Wpedantic
  -Wconversion
  -Wsign-conversion
)

status=0
while IFS= read -r file; do
  if ! clang-tidy-23 --quiet "${file}" --config-file=.clang-tidy -- "${extra_args[@]}"; then
    status=1
  fi
done < <(git ls-files '*.cc')

exit "${status}"
