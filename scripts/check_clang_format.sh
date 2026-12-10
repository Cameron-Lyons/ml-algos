#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"

if ! command -v clang-format-23 >/dev/null 2>&1; then
  cat >&2 <<'EOF'
clang-format-23 is required (CI installs LLVM 23).
Install clang-format-23, then re-run: ./scripts/check_clang_format.sh
Do not fall back to an unversioned clang-format; older majors disagree with CI.
EOF
  exit 1
fi

files=()
while IFS= read -r file; do
  files+=("${file}")
done < <(git ls-files '*.cc' '*.h')

if ((${#files[@]} == 0)); then
  echo "No C/C++ files to check." >&2
  exit 1
fi

clang-format-23 --dry-run --Werror "${files[@]}"
