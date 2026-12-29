#!/bin/sh
# Regenerates ONLY the crate map in AGENTS.md (between the map markers), then lints the hand-written
# part: it is not too long, every runtime `INKU_*` flag read in crates/ is named there, no named flag is gone, and every
# path it names exists. Exits 1 if the lint fails.
#   scripts/agents-map.sh          rewrite the map in the working tree (never stages)
#   scripts/agents-map.sh --check  change nothing; exit 1 if the map is stale or the lint fails
#   as the pre-commit hook (installed by `nix develop`, or: ln -s ../../scripts/agents-map.sh
#   .git/hooks/pre-commit) it also stages AGENTS.md, unless AGENTS.md has unstaged edits of its own.
#   scripts/agents-map.sh files [crate..]   every file of these crates (all: none named), a line each:
#                  path under the crate's src/, size rounded to 50 lines, what its `//!` header says first
# In AGENTS.md itself: a line per crate (its folder, `description`, the inku crates it uses, "gtk" if it
# depends on GTK), so the file every session reads stays small.
set -e
export LC_ALL=C.UTF-8 # (the same order on every machine)
cd "$(git rev-parse --show-toplevel 2>/dev/null || { cd "$(dirname "$0")/.." && pwd; })"
check=; [ "$1" = --check ] && check=1
hook=; [ -n "$GIT_INDEX_FILE" ] && [ -z "$check" ] && hook=1

files() { # a crate's folder
  (cd "$1/src" && find . -name '*.rs' | sed 's|^\./||' | sort | while read -r f; do
    d=$(sed -n '/^\/\/!/!q; s|^//! \{0,1\}||; /^$/q; p' "$f" | tr '\n' ' ' | sed 's/\. .*//; s/[ .]*$//' | cut -c1-170)
    n=$(wc -l < "$f" | tr -d ' '); n=$(( (n + 25) / 50 * 50 )); [ "$n" -gt 0 ] || n=50
    printf '%s ~%sL %s\n' "$f" "$n" "${d:-(NO //! HEADER: add one)}"
  done)
}
if [ "$1" = files ]; then
  shift; [ $# -gt 0 ] || set -- $(ls crates)
  for c; do
    [ -d "crates/$c" ] || { echo "no crate $c; there are: $(ls crates | tr '\n' ' ')" >&2; exit 1; }
    echo "### crates/$c/src/"; files "crates/$c"
  done
  exit
fi

map=$(for c in crates/*/; do
  c=${c%/}; name=${c#crates/}
  desc=$(sed -n 's/^description = "\(.*\)"$/\1/p' "$c/Cargo.toml" | head -1)
  uses=$(sed -n '/^\[dependencies\]/,/^\[/s/^\(inku-[a-z-]*\)[ .].*/\1/p' "$c/Cargo.toml" | sort -u | tr '\n' ' ' | sed 's/ $//; s/ /, /g')
  gtk=; grep -q '^gtk4[ .]' "$c/Cargo.toml" && gtk=' (gtk)'
  printf -- '- **%s**%s: %s%s\n' "$name" "$gtk" "${desc:-(NO description: add one)}" "${uses:+. Uses $uses}"
done)

tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
awk -v map="$map" '
  /<!-- map:start -->/ {print; print map; skip=1; next}
  /<!-- map:end -->/   {skip=0}
  !skip
' AGENTS.md > "$tmp"

# ---- every source file says what it is ----
nohead=$(grep -L '^//!' $(find crates/*/src -name '*.rs') || true)
# ---- lint the hand-written part (everything above the map) ----
fail=0
[ -z "$nohead" ] || { echo "no //! header (what the file is for): $nohead"; fail=1; }
hand=$(sed '/<!-- map:start -->/q' AGENTS.md)
max=12000 # (every session reads it whole: a new rule takes the place of old words)
[ "${#hand}" -le $max ] || { echo "AGENTS.md: the hand-written part is ${#hand} characters, at most $max: merge, shorten or delete lines"; fail=1; }
# runtime flags: string literals in crates/, minus the benchmark's own (`scripts/bench.sh -h`)
for v in $(grep -rhE '"INKU_[A-Z0-9_]+"' crates --include=*.rs --exclude-dir=bench --exclude=build.rs | sed 's/env!("[A-Z_]*")//g' |
  grep -oE '"INKU_[A-Z0-9_]+"' | tr -d '"' | grep -v '^INKU_BENCH' | sort -u); do
  printf '%s' "$hand" | grep -qw "$v" || { echo "AGENTS.md: flag $v is read in crates/ but not named"; fail=1; }
done
for v in $(printf '%s' "$hand" | grep -oE 'INKU_[A-Z0-9_]+' | sort -u); do
  grep -rqw "$v" crates scripts || { echo "AGENTS.md: flag $v is named but no longer in crates/ or scripts/"; fail=1; }
done
# paths: tokens that look like files (crates/..., scripts/..., or *.rs/.sh/.nix/.wgsl/.css), at the
# repo root, under crates/, or under a crate's src/; globs allowed
for p in $(printf '%s' "$hand" | grep -oE '[A-Za-z0-9_./*-]*[A-Za-z0-9_*]\.(rs|sh|nix|wgsl|css|toml)\b|\b(crates|scripts)/[A-Za-z0-9_./*-]*[A-Za-z0-9_*]' | sort -u); do
  case "$p" in .*) continue ;; esac
  # shellcheck disable=SC2086
  ok=; for c in $p crates/$p crates/*/src/$p; do [ -e "$c" ] && ok=1 && break; done
  [ -n "$ok" ] || { echo "AGENTS.md: path $p does not exist (at the root, under crates/ or a crate's src/)"; fail=1; }
done

if [ -n "$check" ]; then
  cmp -s "$tmp" AGENTS.md || { echo "AGENTS.md: map is stale (run scripts/agents-map.sh)"; fail=1; }
  exit $fail
fi
if [ -n "$hook" ] && ! git diff --quiet -- AGENTS.md; then
  # unstaged hand edits: staging the file would commit them too
  cmp -s "$tmp" AGENTS.md || echo "AGENTS.md: map refreshed in the working tree only (it has unstaged edits)"
  cp "$tmp" AGENTS.md
  hook=
else
  cp "$tmp" AGENTS.md
fi
[ -n "$hook" ] && git add AGENTS.md
[ "$fail" = 0 ] || echo "fix AGENTS.md, or commit with --no-verify"
exit $fail
