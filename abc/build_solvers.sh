#!/usr/bin/env bash
# Build the solvers used by the ABC driver with explicit, recorded compiler flags.
#
#   abc/build_solvers.sh [REPO_DIR] [ARCH] [TARGET ...]
#
# REPO_DIR defaults to the repository containing this script, ARCH to x86-64 (portable baseline:
# no FMA/AVX, so results do not depend on the CPU generation; -march=native may change the last
# bits across machines), TARGETS to the two production solvers.
# For each binary app/<name>.sim a record app/<name>.sim.build.json is written (commit, dirty flag,
# compiler version, exact compile command, SHA-256); the driver copies it into run_metadata.json.
# Optional compile-time switches through the environment, e.g. DEFS=-DTOP_LOWER_BOUND=0 abc/build_solvers.sh . native
# (no-bound variant for the theta_ext sensitivity tests); they are recorded as "defs" in the build record.
set -euo pipefail
REPO=$(cd "${1:-$(dirname "$0")/..}" && pwd)
ARCH=${2:-x86-64}
shift $(( $# > 2 ? 2 : $# ))
TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=(water_1D_NNo_noseed_incl water_1D_BkPB_noseed)
cd "$REPO"
mkdir -p iniparser/build app bin
( cd iniparser/build && cmake .. -DBUILD_DOCS=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF >/dev/null && make -j8 >/dev/null )
rm -f iniparser/build/*.so* iniparser/build/*.dylib   # link iniparser statically
EXTRA=()
if [ "$(uname -s)" = Darwin ]; then
  EXTRA=(LIBS="-L./iniparser/build -liniparser -L/opt/homebrew/Cellar/argp-standalone/1.5.0/lib -largp")
fi
COMMIT=$(git rev-parse HEAD 2>/dev/null || echo unknown)
DIRTY=$( [ -n "$(git status --porcelain -- src target Makefile 2>/dev/null)" ] && echo true || echo false )
CC_VERSION=$(gcc --version | head -1)
for t in "${TARGETS[@]}"; do
  rm -f "app/$t.sim"
  LOGF=$(mktemp)
  make ARCH="$ARCH" DEFS="${DEFS:-}" "${EXTRA[@]}" "$t.s" > "$LOGF" 2>&1
  CMD=$(grep -E "^(gcc|cc|clang).* -o app/$t\.sim" "$LOGF" | tail -1)
  OBJ_CMDS=$(grep -E "^(gcc|cc|clang).* -c -o bin/" "$LOGF" | sed 's/"/\\"/g' | awk '{printf "%s\"%s\"", (NR>1?",":""), $0}')
  SHA=$( (sha256sum "app/$t.sim" 2>/dev/null || shasum -a 256 "app/$t.sim") | cut -d' ' -f1)
  cat > "app/$t.sim.build.json" <<EOF
{
  "binary": "app/$t.sim",
  "sha256": "$SHA",
  "git_commit": "$COMMIT",
  "sources_dirty": $DIRTY,
  "arch": "$ARCH",
  "defs": "${DEFS:-}",
  "compiler": "$CC_VERSION",
  "link_command": "$(echo "$CMD" | sed 's/"/\\"/g')",
  "object_commands": [$OBJ_CMDS],
  "host": "$(hostname)",
  "uname": "$(uname -srm)",
  "built": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
  rm -f "$LOGF"
  echo "built app/$t.sim ($SHA)"
done
