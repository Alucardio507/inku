#!/usr/bin/env bash
# Everyday commands, the same for people and AIs. Each prints the verdict and what is wrong, nothing
# else; the full output goes to files whose place is named. Works in and outside `nix develop`.
#   scripts/dev.sh check [crate..]   clippy, AGENTS.md and the tests (all crates, or only those named)
#        --strict                    a test that had to skip (no GPU, no display) counts as failed
#   scripts/dev.sh clean [--yes]     show what the build caches take, ask, then delete them
# Exit: 0 all well, 1 something is wrong, 2 bad usage.
set -uo pipefail
cd "$(dirname "$0")/.."
usage() { sed -n '4,/^# Exit/p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
if ! command -v cargo >/dev/null && [ "${1:-}" = check ]; then exec nix develop -c "$0" "$@"; fi

out=target/check # the last check's output, one file per step
bad=0
fail() { bad=1; echo "FAIL $*"; }

# cargo, quietly, into a log. A stale incremental cache shows as an undefined symbol at link time:
# clear it and try once more.
build() { # log, cargo arguments
  local log=$1; shift
  cargo "$@" >"$log" 2>&1 && return
  if grep -qE 'undefined (reference|symbol)' "$log"; then
    echo "stale incremental cache: cleared, building again"
    rm -rf target/debug/incremental
    cargo clean -q $(sed -n 's|^name = "\(inku.*\)"|-p \1|p' crates/*/Cargo.toml)
    cargo "$@" >"$log" 2>&1 && return
  fi
  return 1
}

check() {
  local strict='' crates=() started=$SECONDS a
  for a in "$@"; do
    case $a in
      --strict) strict=1 ;;
      -*) usage ;;
      *) [ -d "crates/$a" ] || { echo "no crate $a (crates/)"; exit 2; }; crates+=(-p "$a") ;;
    esac
  done
  mkdir -p $out && rm -f $out/*
  scripts/agents-map.sh --check >$out/agents.txt 2>&1 || { fail "AGENTS.md"; cat $out/agents.txt; }

  if ! build $out/build.txt test --no-run --message-format=json-render-diagnostics "${crates[@]}"; then
    fail "build ($out/build.txt)"; grep -v '^{' $out/build.txt | grep -E '^error' -A12 | head -60; exit 1
  fi
  # Every crate's tests at once, each from its own folder (as cargo runs them).
  local names=() pids=() i exe dir name
  while read -r dir exe; do
    name=$(basename "$dir"); names+=("$name")
    (cd "$dir" && INKU_TEST_STRICT=$strict "$exe" >"$OLDPWD/$out/$name.txt" 2>&1) & pids+=($!)
  done < <(sed -n 's|^{"reason":"compiler-artifact".*"manifest_path":"\([^"]*\)/Cargo.toml".*"executable":"\([^"]*\)".*|\1 \2|p' $out/build.txt | sort -u)
  build $out/clippy.txt clippy --all-targets "${crates[@]}" -- -D warnings ||
    { fail "clippy ($out/clippy.txt)"; grep -E '^(error|warning)' -A8 $out/clippy.txt | head -60; }
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" && continue
    name=${names[$i]}; fail "tests of $name ($out/$name.txt)"
    # Each failed test with what it said (the panic, its place), not the list of those that passed.
    sed -n '/^failures:$/,/^failures:$/p' "$out/$name.txt" | grep -v '^failures:$' | cut -c1-400 | head -60
    grep -q '^failures:$' "$out/$name.txt" || tail -15 "$out/$name.txt" # (it died)
  done

  local passed skipped
  passed=$(cat $out/*.txt | sed -n 's/^test result: .* \([0-9]*\) passed.*/\1/p' | awk '{n += $1} END {print n + 0}')
  skipped=$(cat $out/*.txt | grep '^SKIPPED ' | cut -d' ' -f2 | sort -u | wc -l)
  if [ "$skipped" -gt 0 ]; then
    echo "SKIPPED $skipped tests did not test anything here:"
    cat $out/*.txt | grep '^SKIPPED ' | sort -u | sed 's/^SKIPPED [^ ]*: //' | sort | uniq -c
  fi
  [ $bad = 0 ] && echo "ok: clippy clean, $((passed - skipped)) tests passed, $skipped skipped, in $((SECONDS - started)) s ($out/)"
  exit $bad
}

clean() {
  local base=${XDG_CACHE_HOME:-$HOME/.cache}/inku/bench-base/target dirs=() d answer
  for d in target/debug target/release "$base"; do [ -d "$d" ] && dirs+=("$d"); done
  [ ${#dirs[@]} -gt 0 ] || { echo "nothing to delete"; exit 0; }
  du -sh "${dirs[@]}"
  if [ "${1:-}" != --yes ]; then
    read -rp "Delete these build caches? The next builds start from nothing. [y/N] " answer
    [ "$answer" = y ] || { echo "nothing deleted"; exit 0; }
  fi
  rm -rf "${dirs[@]}"
}

case "${1:-}" in
  check | clean) cmd=$1; shift; "$cmd" "$@" ;;
  *) usage ;;
esac
