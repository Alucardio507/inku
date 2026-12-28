#!/usr/bin/env bash
# Everyday commands, the same for people and AIs. Each prints the verdict and what is wrong, nothing
# else; the full output goes to files whose place is named. Works in and outside `nix develop`.
#   scripts/dev.sh check [crate..]   clippy, AGENTS.md and the tests (all crates, or only those named)
#        --strict                    a test that had to skip (no GPU, no display) counts as failed
#   scripts/dev.sh try [secs] [K=V..] [key:F12 | key:ctrl+z | text:words ..]   the app itself, out of sight, with settings and a cache of its own:
#                                    (`app:inku-refs open:folder`: the references window, on a folder)
#                                    a picture of its window (target/try/window.png) and its log
#   scripts/dev.sh report [n]        the newest problem report the user saved (n: the nth newest)
#   scripts/dev.sh log [n]           the newest log of the user's own runs (n: the nth newest)
#   scripts/dev.sh clean [--yes]     show what the build caches take, ask, then delete them
# Exit: 0 all well, 1 something is wrong, 2 bad usage.
set -uo pipefail
cd "$(dirname "$0")/.."
usage() { sed -n '4,/^# Exit/p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
# (A cargo of the machine's own is not enough: GTK, libjxl and the right Rust are in the Nix shell.)
if [[ "${1:-}" =~ ^(check|try)$ ]] && command -v nix >/dev/null && { [ -z "${IN_NIX_SHELL:-}" ] || ! command -v cargo >/dev/null; }; then
  exec nix develop -c "$0" "$@"
fi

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
  # Every crate's tests at once, each from its own folder (as cargo runs them). (Appended: a crate may have two programs.)
  local names=() pids=() i exe dir name
  while read -r dir exe; do
    name=$(basename "$dir"); names+=("$name")
    (cd "$dir" && INKU_TEST_STRICT=$strict "$exe" >>"$OLDPWD/$out/$name.txt" 2>&1) & pids+=($!)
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
  skipped=$(cat $out/*.txt | grep -a '^SKIPPED ' | cut -d' ' -f2 | sort -u | wc -l)
  if [ "$skipped" -gt 0 ]; then
    echo "SKIPPED $skipped tests did not test anything here:"
    cat $out/*.txt | grep -a '^SKIPPED ' | sort -u | sed 's/^SKIPPED [^ ]*: //' | sort | uniq -c
  fi
  [ $bad = 0 ] && echo "ok: clippy clean, $((passed - skipped)) tests passed, $skipped skipped, in $((SECONDS - started)) s ($out/)"
  exit $bad
}

try() {
  local secs=6 home=$PWD/target/try program=inku grim a envs=() keys=() open=()
  for a in "$@"; do
    case $a in
      key:* | text:*) keys+=("$a") ;;
      app:*) program=${a#app:} ;;
      open:*) open+=("$(realpath "${a#open:}")") ;;
      *=*) envs+=("$a") ;;
      *[!0-9]* | '') usage ;;
      *) secs=$a ;;
    esac
  done
  rm -rf "$home" && mkdir -p "$home"/{config,cache,data}
  build "$home/build.txt" build || { echo "FAIL build"; grep -E '^error' -A12 "$home/build.txt" | head -40; exit 1; }
  echo "app.diagnostic_log = true" >"$home/config/inku"
  . scripts/headless.sh
  headless_start 60 || exit 1
  env "${headless_env[@]}" GDK_BACKEND=wayland XDG_CONFIG_HOME="$home/config" XDG_CACHE_HOME="$home/cache" XDG_DATA_HOME="$home/data" \
    "${envs[@]}" "target/debug/$program" "${open[@]}" >"$home/output.txt" 2>&1 &
  local app=$! code
  if [ ${#keys[@]} -gt 0 ]; then
    local wtype mods m
    wtype=$(command -v wtype || echo "$(nix build --no-link --print-out-paths nixpkgs#wtype 2>/dev/null | tail -1)/bin/wtype")
    sleep 3
    for a in "${keys[@]}"; do
      if [[ $a = text:* ]]; then mods=("${a#text:}")
      else
        mods=(); a=${a#key:}
        while [[ $a = *+* ]]; do m=${a%%+*}; a=${a#*+}; mods+=(-M "$m"); done
        mods+=(-k "$a")
      fi
      env "${headless_env[@]}" "$wtype" -s 250 "${mods[@]}"; sleep 0.5 # (at once, the first key is lost)
    done
  fi
  sleep "$secs"
  grim=$(command -v grim || echo "$(nix build --no-link --print-out-paths nixpkgs#grim 2>/dev/null | tail -1)/bin/grim")
  [ -x "$grim" ] && env "${headless_env[@]}" "$grim" "$home/window.png"
  # (Closed as a user would, so its log is whole; killed if it asks something first.)
  if kill -0 "$app" 2>/dev/null; then
    "${headless_msg[@]}" kill >/dev/null 2>&1
    for _ in $(seq 20); do kill -0 "$app" 2>/dev/null || break; sleep 0.1; done
    kill "$app" 2>/dev/null
    echo "ran $secs s"; wait "$app" 2>/dev/null
  else wait "$app"; code=$?; echo "FAIL it ended by itself, exit $code"; bad=1; fi
  echo "== terminal"; head -40 "$home/output.txt"
  echo "== log"; cat "$home"/cache/inku/inku-*.log 2>/dev/null | cut -c1-600
  ls "$home"/window.png "$home"/cache/inku/gpu-report-* 2>/dev/null
  exit $bad
}

log() {
  local dir=${XDG_CACHE_HOME:-$HOME/.cache}/inku file
  file=$(ls -t "$dir"/inku-*.log 2>/dev/null | sed -n "${1:-1}p")
  [ -n "$file" ] || { echo "no log in $dir: no run had a problem (Settings > Diagnostic log keeps one of every run)"; exit 1; }
  echo "$file"; cut -c1-1000 "$file"
}

report() {
  local dir=${XDG_DATA_HOME:-$HOME/.local/share}/inku/reports folder
  folder=$(ls -td "$dir"/*/ 2>/dev/null | sed -n "${1:-1}p")
  [ -n "$folder" ] || { echo "no report in $dir (the user saves one with Settings > Report a problem, or F12)"; exit 1; }
  ls -d "$folder"*; echo; cat "$folder/report.md"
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
  check | try | log | report | clean) cmd=$1; shift; "$cmd" "$@" ;;
  *) usage ;;
esac
