#!/bin/sh
# Regenerates ONLY the file map in AGENTS.md (between the map markers), then lints the hand-written
# part: every runtime `INKU_*` flag read in src/ is named there, no named flag is gone, and every
# path it names exists. Exits 1 if the lint fails.
#   scripts/agents-map.sh          rewrite the map in the working tree (never stages)
#   scripts/agents-map.sh --check  change nothing; exit 1 if the map is stale or the lint fails
#   as the pre-commit hook (installed by `nix develop`, or: ln -s ../../scripts/agents-map.sh
#   .git/hooks/pre-commit) it also stages AGENTS.md, unless AGENTS.md has unstaged edits of its own.
# Map line per file: path under src/, size rounded to 50 lines, "gtk" if non-test code uses GTK,
# first `//!` sentence.
set -e
cd "$(git rev-parse --show-toplevel 2>/dev/null || { cd "$(dirname "$0")/.." && pwd; })"
check=; [ "$1" = --check ] && check=1
hook=; [ -n "$GIT_INDEX_FILE" ] && [ -z "$check" ] && hook=1

map=$(cd src && find . -name '*.rs' | sed 's|^\./||' | sort | while read -r f; do
  d=$(grep -m1 '^//!' "$f" | sed 's|^//! \{0,1\}||; s/\. .*//; s/\.$//')
  [ -n "$d" ] || d='(NO //! HEADER: add one)'
  d=$(printf '%s' "$d" | awk '{ if (length($0) > 72) { s = substr($0, 1, 72); sub(/ [^ ]*$/, "", s); print s } else print }' | sed -E ':a; s/[ ,:;(-]+$//; s/ (a|an|the|and|or|of|to|in|on|at|by|as|is|are|for|with|from|that|which|inside|over|its|it)$//; ta')
  # GTK = non-test, non-comment code naming gtk4 other than gtk4::glib (timers, random, log hooks)
  g=$(awk '/^#\[cfg\(test\)\]/{exit} !/^[ \t]*\/\//' "$f" | grep gtk4 | grep -v 'gtk4::glib' | head -1)
  # a child module that glob-imports its parent (`use super::*;`) inherits the parent's GTK
  p=$(dirname "$f"); [ "$(basename "$f")" = mod.rs ] && p=
  if [ -z "$g" ] && [ -n "$p" ] && [ "$p" != . ] && grep -q '^use super::\*;' "$f"; then
    for pf in "$p/mod.rs" "$p.rs"; do
      [ -f "$pf" ] && g=$(awk '/^#\[cfg\(test\)\]/{exit} !/^[ \t]*\/\//' "$pf" | grep gtk4 | grep -v 'gtk4::glib' | head -1)
    done
  fi
  # rounded so an ordinary commit does not churn the map
  n=$(wc -l < "$f" | tr -d ' '); n=$(( (n + 25) / 50 * 50 )); [ "$n" -gt 0 ] || n=50
  printf '%s ~%sL%s %s\n' "$f" "$n" "${g:+ gtk}" "$d"
done)

tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT
awk -v map="$map" '
  /<!-- map:start -->/ {print; print map; skip=1; next}
  /<!-- map:end -->/   {skip=0}
  !skip
' AGENTS.md > "$tmp"

# ---- lint the hand-written part (everything above the map) ----
fail=0
hand=$(sed '/<!-- map:start -->/q' AGENTS.md)
# runtime flags: string literals in src/, minus the benchmark's own (`scripts/bench.sh -h`)
for v in $(grep -rhoE '"INKU_[A-Z0-9_]+"' src --exclude-dir=bench | tr -d '"' | grep -v '^INKU_BENCH' | sort -u); do
  printf '%s' "$hand" | grep -qw "$v" || { echo "AGENTS.md: flag $v is read in src/ but not named"; fail=1; }
done
for v in $(printf '%s' "$hand" | grep -oE 'INKU_[A-Z0-9_]+' | sort -u); do
  grep -rqw "$v" src scripts || { echo "AGENTS.md: flag $v is named but no longer in src/ or scripts/"; fail=1; }
done
# paths: tokens that look like files (src/..., scripts/..., or *.rs/.sh/.nix/.wgsl/.css), at the
# repo root or under src/; globs allowed
for p in $(printf '%s' "$hand" | grep -oE '[A-Za-z0-9_./*-]*[A-Za-z0-9_*]\.(rs|sh|nix|wgsl|css)\b|\b(src|scripts|testdata)/[A-Za-z0-9_./*-]*[A-Za-z0-9_*]' | sort -u); do
  case "$p" in .*) continue ;; esac
  # shellcheck disable=SC2086
  ok=; for c in $p src/$p; do [ -e "$c" ] && ok=1 && break; done
  [ -n "$ok" ] || { echo "AGENTS.md: path $p does not exist (at the root or under src/)"; fail=1; }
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
