#!/bin/sh
# Regenerates ONLY the file map in AGENTS.md (between the map markers). Run from anywhere.
# Per file: path under src/, line count, "gtk" if non-test code uses GTK, first `//!` sentence.
# Auto-run:  ln -sf ../../scripts/agents-map.sh .git/hooks/pre-commit
set -e
cd "$(dirname "$0")/.."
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
  printf '%s %sL%s %s\n' "$f" "$(wc -l < "$f" | tr -d ' ')" "${g:+ gtk}" "$d"
done)
tmp=$(mktemp)
awk -v map="$map" '
  /<!-- map:start -->/ {print; print map; skip=1; next}
  /<!-- map:end -->/   {skip=0}
  !skip
' AGENTS.md > "$tmp" && mv "$tmp" AGENTS.md
[ -d .git ] && git add AGENTS.md 2>/dev/null || true
