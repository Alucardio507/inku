#!/bin/sh
# Regenerates ONLY the crate map in AGENTS.md (between the map markers), then lints the hand-written
# part: it is not too long, every runtime `INKU_*` flag read in crates/ is named there, no named flag is gone, and every
# path it names exists. Then the rules of the code a machine can decide: no code twice, GTK and versions where they belong,
# GPU submits by name. Exits 1 if any of it fails.
#   scripts/agents-map.sh          rewrite the map in the working tree (never stages)
#   scripts/agents-map.sh --check  change nothing; exit 1 if the map is stale or the lint fails
#   as the pre-commit hook (installed by `nix develop`, or: ln -s ../../scripts/agents-map.sh
#   .git/hooks/pre-commit) it also stages AGENTS.md, unless AGENTS.md has unstaged edits of its own.
#   scripts/agents-map.sh files [crate..]   every file of these crates (all: none named), a line each:
#                  path under the crate's src/, size rounded to 50 lines, what its `//!` header says first
#   scripts/agents-map.sh has <word..>      what there is already: every function, type, constant and macro with all these words
#                  (parts of words, any case) in its name (these first), its signature or its `///` lines; not tests
#   scripts/agents-map.sh prune [crate..]   where to cut (all: none named): blocks that are alike but not equal, code kept only
#                  for tests, the longest functions. Places to read, not verdicts: a table or a reference may well stay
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

if [ "$1" = has ]; then
  shift; [ $# -gt 0 ] || { echo "has what? words, as: has round rect" >&2; exit 1; }
  # shellcheck disable=SC2046
  awk -v words="$*" '
    BEGIN { n = split(tolower(words), w, " ") }
    FNR == 1 { doc = ""; skip = FILENAME ~ /tests?\.rs|trial/ }
    /^(pub(\([a-z]*\))? )?mod [a-z_]*tests? \{/ { skip = 1 }
    skip { next }
    /^[ \t]*\/\/\/ ?/ { sub(/^[ \t]*\/\/\/ ?/, ""); doc = doc (doc == "" ? "" : " ") $0; next }
    /^[ \t]*#\[/ { next }
    /^[ \t]*(pub(\([a-z]+\))? )?((const|async|unsafe) )*(fn|struct|enum|trait|type|const|static|macro_rules!) / {
      sig = $0; gsub(/^[ \t]+|[ \t]*[{=].*$/, "", sig); all = tolower(sig " " doc)
      for (i = 1; i <= n && index(all, w[i]); i++);
      if (i > n) {
        out = FILENAME ":" FNR " " substr(sig, 1, 150) (doc == "" ? "" : "  // " substr(doc, 1, 150))
        name = tolower(sig); sub(/[(<:;].*/, "", name)
        for (i = 1; i <= n && index(name, w[i]); i++);
        if (i > n) named[++a] = out; else told[++b] = out
      }
    }
    { doc = "" }
    END {
      for (i = 1; i <= a + b && i <= 40; i++) print i <= a ? named[i] : told[i - a]
      if (a + b > 40) print "and " a + b - 40 " more: add a word"
      if (!(a + b)) print "nothing: try one word, or another word for it"
    }
  ' $(find crates/*/src -name '*.rs' | sort)
  exit
fi

# Files that are only tests: those named so, and the modules declared under a `#[cfg(test)]`.
testmods=$(grep -rhA1 '^#\[cfg(.*test' crates --include=*.rs | sed -n 's/^\(pub\(([a-z]*)\)\{0,1\} \)\{0,1\}mod \([a-z_]*\);.*/\3/p' | sort -u | tr '\n' '|')
testfile="/(${testmods}tests?|trial)(/[a-z_/]*)?[.]rs$|/inku-hands/"

if [ "$1" = prune ]; then
  shift; [ $# -gt 0 ] || set -- $(ls crates)
  for c; do [ -d "crates/$c" ] || { echo "no crate $c" >&2; exit 1; }; done
  # shellcheck disable=SC2046
  awk -v T="$testfile" -v W=7 '
    function shape(s,  out, w) { # the line with every name as x and every number as 0
      gsub(/"[^"]*"/, "S", s); out = ""
      while (match(s, /[A-Za-z0-9_]+/)) {
        w = substr(s, RSTART, RLENGTH)
        out = out substr(s, 1, RSTART - 1) (w in kw ? w : w ~ /^[0-9]/ ? "0" : "x"); s = substr(s, RSTART + RLENGTH)
      }
      return out s
    }
    BEGIN { split("let mut fn pub if else match for in while loop return self Self struct impl as ref move Some None Ok Err true false", k, " "); for (i in k) kw[k[i]] }
    FNR == 1 { skip = FILENAME ~ T; n = 0; name = ""; attr = ""; run = "" }
    /^(pub(\([a-z]*\))? )?mod [a-z_]*tests? \{/ { skip = 1 }
    skip { next }
    { s = $0; sub(/\/\/.*/, "", s) }
    s ~ /^[ \t]*#\[/ { attr = attr s; next }
    name == "" && s ~ /^[ \t]*(pub(\([a-z]+\))? )?((const|async|unsafe) )*fn / && s !~ /[;}][ \t]*$/ {
      name = s; sub(/.*fn /, "", name); sub(/[^A-Za-z0-9_].*/, "", name)
      match(s, /^[ \t]*/); close_ = substr(s, 1, RLENGTH) "}"; from = FNR; only = attr ~ /cfg\(test/
    }
    name != "" && $0 == close_ {
      size = FNR - from + 1
      if (only) { if (size >= 8) tests = tests "  " FILENAME ":" from " " name " (" size ")\n" }
      else if (size >= 100) long_[size * 100000 + ++nl] = FILENAME ":" from " " name
      name = ""
    }
    s !~ /^[ \t]*$/ { attr = "" }
    {
      gsub(/^[ \t]+|[ \t]+$/, "", s)
      if (length(s) < 4 || s ~ /^use / || s ~ /^(pub )?[a-z_]+: [^({]*,$/ || s ~ /^[A-Za-z0-9_]+ = [a-z_]+\(.*[,;]$/) next
      line[++n] = shape(s); at[n] = FNR
      if (n < W) next
      b = ""; for (i = n - W + 1; i <= n; i++) b = b line[i] "\n"
      if (length(b) < 190) next
      here = at[n - W + 1]
      if (!(b in seen)) { seen[b] = FILENAME; row[b] = here; next }
      if (seen[b] == FILENAME && here - row[b] < 25) next
      key = FILENAME " " seen[b]
      if (key == run && here - last < 12) { len[runs]++; last = here; next }
      run = key; last = here; len[++runs] = W; what[runs] = FILENAME ":" here "  ~  " seen[b] ":" row[b]
    }
    END {
      print "alike (lines, here ~ there): one function with a parameter?"
      for (want = 200; want >= W && shown < 25; want--) for (r = 1; r <= runs && shown < 25; r++) if (len[r] == want) { print "  " want " " what[r]; shown++ }
      if (!shown) print "  none"
      printf "kept only for tests (8 lines or more): does a test still need it?\n%s", tests == "" ? "  none\n" : tests
      print "functions of 100 lines or more: is part of it a list, or said twice?"
      m = 0; for (size in long_) order[++m] = size + 0
      for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++) if (order[j] > order[i]) { t = order[i]; order[i] = order[j]; order[j] = t }
      for (i = 1; i <= m && i <= 25; i++) print "  " int(order[i] / 100000) " " long_[order[i]]
    }
  ' $(for c; do find "crates/$c/src" -name '*.rs'; done | sort)
  exit
fi

map=$(for c in crates/*/; do
  c=${c%/}; name=${c#crates/}
  desc=$(sed -n 's/^description = "\(.*\)"$/\1/p' "$c/Cargo.toml" | head -1)
  uses=$(sed -n '/^\[dependencies\]/,/^\[/s/^\(inku-[a-z-]*\)[ .].*/\1/p' "$c/Cargo.toml" | sort -u | tr '\n' ' ' | sed 's/ $//; s/ /, /g')
  gtk=; grep -q '^gtk4[ .]' "$c/Cargo.toml" && gtk=' (gtk)'
  printf -- '- **%s**%s: %s%s\n' "$name" "$gtk" "${desc:-(NO description: add one)}" "${uses:+. Uses $uses}"
done)

tmp=$(mktemp -p "${TMPDIR:-/dev/shm}"); trap 'rm -f "$tmp"' EXIT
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
size=$(printf %s "$hand" | wc -c) # (bytes: characters are counted by the locales a machine has)
[ "$size" -le $max ] || { echo "AGENTS.md: the hand-written part is $size bytes, at most $max: merge, shorten or delete lines"; fail=1; }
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

# ---- rules of the code ----
# The same code twice: this many equal lines in a row, outside tests (lists of fields are data, not code).
twice=$(find crates/*/src -name '*.rs' | sort | xargs awk -v N=8 '
  FNR == 1 { skip = FILENAME ~ /tests?\.rs|trial|testing/; n = 0; last = -1 }
  /^(pub(\([a-z]*\))? )?mod [a-z_]*tests? \{/ { skip = 1 }
  skip { next }
  {
    s = $0; sub(/\/\/.*/, "", s); gsub(/^[ \t]+|[ \t]+$/, "", s)
    if (length(s) < 4 || s ~ /^use / || s ~ /^#\[/ || s ~ /^(pub )?[a-z_]+: [^({]*,$/) next
    line[++n] = s; at[n] = FNR
    if (n < N) next
    block = ""; for (i = n - N + 1; i <= n; i++) block = block line[i] "\n"
    if (!(block in seen)) seen[block] = FILENAME ":" at[n - N + 1]
    else { if (last != n - 1) print "  " FILENAME ":" at[n - N + 1] " repeats " seen[block]; last = n }
  }')
[ -z "$twice" ] || { printf 'the same code twice (make one of it, in the lowest crate both can use):\n%s\n' "$twice"; fail=1; }
# Used by nothing: rustc is silent about a `pub` item no crate uses. Its name stands only where it is defined, outside tests
# (shaders count as use). What is for tests has `#[cfg(test)]`, a `testing` feature, or says "for tests" in its `///`.
unused=$(find crates/*/src \( -name '*.rs' -o -name '*.wgsl' \) | sort | xargs awk -v T="$testfile" '
  FNR == 1 { skip = FILENAME ~ T; given = 0; mark = over = "" }
  /^(pub(\([a-z]*\))? )?mod [a-z_]*tests? \{/ { skip = 1 }
  skip { next }
  over != "" { if ($0 == over) over = ""; next }
  /^[ \t]*(\/\/\/|#\[)/ { mark = mark " " $0; next }
  { s = $0; sub(/\/\/.*/, "", s) }
  mark ~ /cfg\(.*test/ && s ~ /^ *(pub(\([a-z]*\))? )?(impl|mod).*\{ *$/ { match(s, /^ */); over = substr(s, 1, RLENGTH) "}"; mark = ""; next }
  s ~ /^ *((unsafe )?impl.* for |(pub(\([a-z]*\))? )?trait ).*\{ *$/ { match(s, /^ */); given = 1; end = substr(s, 1, RLENGTH) "}" } # (called by whoever asks for the trait)
  given && $0 == end { given = 0 }
  FILENAME ~ /rs$/ && s ~ /^[ \t]*(pub(\([a-z]+\))? )?((const|async|unsafe) )*(fn|struct|enum|type|const|static) [A-Za-z]/ {
    name = s; sub(/^[ \t]*(pub(\([a-z]+\))? )?((const|async|unsafe) )*(fn|struct|enum|type|const|static) (mut )?/, "", name); sub(/[^A-Za-z0-9_].*/, "", name)
    defs[name]++
    if (!given && name != "main" && tolower(mark) !~ /cfg\(.*test|for tests?[^a-z]/) at[name] = FILENAME ":" FNR
  }
  s !~ /^[ \t]*$/ { mark = "" }
  { while (match(s, /[A-Za-z0-9_]+/)) { uses[substr(s, RSTART, RLENGTH)]++; s = substr(s, RSTART + RLENGTH) } }
  END { for (n in at) if (uses[n] <= defs[n]) print "  " at[n] " " n }' | sort)
[ -z "$unused" ] || { printf 'used by nothing but tests, if that (delete it with its tests, or mark it as for tests):\n%s\n' "$unused"; fail=1; }
# GTK: only these, and what uses them. One more is a decision of the user.
for c in $(grep -l '^gtk4[ .]' crates/*/Cargo.toml | sed 's|crates/||; s|/.*||'); do
  case $c in inku | inku-backdrop | inku-compositor | inku-picture | inku-refs | inku-render | inku-ui) ;;
    *) echo "crates/$c: uses GTK, and is not one of the crates that may"; fail=1 ;; esac
done
for gtk in backdrop compositor picture refs render ui; do
  for c in $(grep -l "^inku-$gtk[ .]" crates/*/Cargo.toml); do
    grep -q '^gtk4[ .]' "$c" || { echo "$c: uses inku-$gtk, which is GTK, and is not a crate that may"; fail=1; }
  done
done
own=$(grep -nE '^[a-z0-9_-]+ *= *("[0-9^=~*]|\{.*version *=)' crates/*/Cargo.toml || true)
[ -z "$own" ] || { printf 'a version outside the root Cargo.toml (use name.workspace = true):\n%s\n' "$own"; fail=1; }
submits=$(find crates/*/src -name '*.rs' ! -path 'crates/inku-gpu/*' ! -name 'tests.rs' | xargs awk '
  FNR == 1 { skip = 0 } /^(pub(\([a-z]*\))? )?mod [a-z_]*tests? \{/ { skip = 1 }
  !skip && !/^[ \t]*\/\// && /queue(\(\))?\.submit\(/ { print "  " FILENAME ":" FNR }')
[ -z "$submits" ] || { printf 'queue.submit (use GpuContext::submit, so a hang has a name):\n%s\n' "$submits"; fail=1; }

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
[ "$fail" = 0 ] || echo "fix what is named above, or commit with --no-verify"
exit $fail
