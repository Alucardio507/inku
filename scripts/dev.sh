#!/usr/bin/env bash
# Everyday commands, the same for people and AIs. Each prints the verdict and what is wrong, nothing
# else; the full output goes to files whose place is named. Works in and outside `nix develop`.
#   scripts/dev.sh check [crate..] [word..]   clippy, AGENTS.md, then the tests of what changed since it
#                                    last passed, stopped at the first failure. With words: only the tests
#                                    with one in their name, always run, no clippy
#        --deep                      every test, also unchanged ones and the slow trial of the references
#                                    window, all to their end (what CI runs)
#        --strict                    a test that had to skip (no GPU, no display) counts as failed
#   scripts/dev.sh try [secs] [K=V..] [app:inku-refs] [open:folder] [action..]
#                                    the app, out of sight, with settings and a cache of its own: does the
#                                    actions, prints what is wrong, its log, its picture (target/try/window.png).
#                                    Ends when nothing new happens (with secs: after them); after a problem
#                                    (picture of that moment: problem.png) once no other follows.
#        --keep                      a problem does not end it (one that is expected)
#   scripts/dev.sh live start [K=V..] [app:..] [open:..]   the same, kept open to look into something:
#   scripts/dev.sh live [action..]   does them, then prints what changed in the app's state and its picture
#   scripts/dev.sh live stop         closes it (it does so itself after 10 min unused)
#        actions, places in pixels of the picture: key:ctrl+z text:words click:x,y rclick:x,y drag:x,y,x,y..
#        mdrag:.. move:x,y down:x,y up:x,y (or a key, down:n: held between actions) wheel:3 hold:ctrl+shift (hold: lets go) wait:ms
#   scripts/dev.sh narrow [what try takes]   does it again with each part of the engine switched off: the
#                                    part without which the problem is gone is where to look
#   scripts/dev.sh pace [K=V..] [hz:240,75] [at:X] [size:WxH] [bin:PATH..]
#                                    pictures a second on KDE's KWin, out of sight, with the living background to a made-up
#                                    song and copies of the user's settings; 20 s for each program. hz: a 2560x1440 screen
#                                    for each rate, side by side; at: the window's left edge (at:1700 is across two);
#                                    bin: these instead of a new build (keep target/debug/inku from before a change)
#   scripts/dev.sh shader [REV] [what sound_show takes..]
#                                    the living background's shaders against those of a git revision (HEAD): GPU time of each
#                                    pass, and how far the colours are apart, at three moments (only=Letters: with that effect)
#   scripts/dev.sh report [n]        the newest problem report the user saved (n: the nth newest)
#   scripts/dev.sh log [n]           the newest log of the user's own runs (n: the nth newest)
#   scripts/dev.sh clean [--old] [--yes]   show what the build caches take, ask, then delete them
#        --old                       only what builds of inku's own crates left more than 3 days ago (the libraries stay built)
# Exit: 0 all well, 1 something is wrong, 2 bad usage.
set -uo pipefail
cd "$(dirname "$0")/.."
usage() { sed -n '4,/^# Exit/p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
# (A cargo of the machine's own is not enough: GTK, libjxl and the right Rust are in the Nix shell.)
if [[ "${1:-}" =~ ^(check|try|live|narrow|pace|shader)$ ]] && command -v nix >/dev/null && { [ -z "${IN_NIX_SHELL:-}" ] || ! command -v cargo >/dev/null; }; then
  exec nix develop -c "$0" "$@"
fi

out=target/check # the last check's output, one file per step
bad=0
fail() { bad=1; echo "FAIL $*"; }

# Throwaway files (windows' homes, pictures, tests' temporary files) are kept in memory: writing them to
# the SSD on every run would only wear it. target/<name> is then a link there; they go with a restart.
in_ram() { # name: an empty folder target/<name>
  local dir=/dev/shm/inku-$UID-$(cksum <<<"$PWD" | cut -d' ' -f1)/$1
  rm -rf "target/${1:?}"; mkdir -p target
  if rm -rf "${dir:?}" 2>/dev/null && mkdir -p -m 700 "$dir" 2>/dev/null; then ln -s "$dir" "target/$1"; else mkdir "target/$1"; fi
}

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

# One test program (or a share of its tests) in the background, in a process group of its own: stopping
# it takes all it started along. What it prints is seen at once (--nocapture), not only at its end.
names=() pids=()
start() { # name, its folder, the program, its arguments
  local name=$1 dir=$2; shift 2
  # (The tests of saving stay on the disk drawings are saved to.)
  local -x TMPDIR=$PWD/target/tmp
  if [ "$name" = inku-file ]; then TMPDIR=$PWD/target/disk; rm -rf "$TMPDIR"; mkdir -p "$TMPDIR"; fi
  (cd "$dir" && INKU_TEST_STRICT=$strict exec setsid "$@" --nocapture) >"$out/$name.txt" 2>&1 &
  names+=("$name"); pids+=($!)
}
stop_all() { local p; for p in "${pids[@]}"; do kill -- "-$p" 2>/dev/null; done; }

# What a failed window left, kept past the next run (which empties target/tmp): a fault that comes once in many runs has no other witness.
keep() { # its folder
  local to; to=target/failed/$(date +%Y%m%d-%H%M%S)-${1##*/}
  mkdir -p "$to" && cp -r "$1"/cache/inku/. "$1"/*.png "$to" 2>/dev/null
  echo "   kept: $to"; ls -dt target/failed/*/ | tail -n +21 | xargs -r rm -r
}
# What the kernel said of the GPU since $1 (a time as in $EPOCHSECONDS): memory read that is not there, hangs, and whose they were.
gpu_faults() {
  local said; said=$(journalctl -k -q --since "@$1" --no-pager -o cat 2>/dev/null | grep -E 'page fault|ring .* timeout|GPU reset|^[^:]*:? .* Process .* pid' | sed -E 's/^amdgpu [0-9a-f:.]+: *//')
  [ -z "$said" ] || { echo "THE GPU FAULTED meanwhile (kernel log): other failures here may only follow from it"; sort <<<"$said" | uniq -c | sort -rn | cut -c1-200 | head -6; }
}

# A failed test, by what it said when it failed (the panic and its place).
explain() { # log
  local tests t
  mapfile -t tests < <(grep -aoE 'test [^ ]+ \.\.\. FAILED' "$1" | cut -d' ' -f2 | sort -u)
  for t in "${tests[@]:0:8}"; do
    echo "-- $t"; grep -aF -A12 "thread '$t'" "$1" | grep -avE '^test .* ok$|^note: run with' | cut -c1-400 | head -20
  done
  [ ${#tests[@]} -gt 0 ] || tail -15 "$1" | cut -c1-400 # (it died)
  # (A window's own log knows more than the test: a GPU that stood still, a background that gave up.)
  grep -aoP 'its log and pictures of it: \K[^)]+' "$1" | sort -u | while read -r t; do
    grep -ahE '^\+[0-9.]+s +(WARN|ERROR)' "$t"/cache/inku/{inku-*.log,state.txt} 2>/dev/null | grep -v 'accessibility bus' | cut -c1-300 | sort -u | sort -V | head -6 | sed "s|^|   ${t##*/}: |"
    keep "$t"
  done
}

check() {
  local strict='' deep='' crates=() words=() started=$SECONDS since=$EPOCHSECONDS a i
  for a in "$@"; do
    case $a in
      --strict) strict=1 ;;
      --deep) deep=1 ;;
      -*) usage ;;
      *) if [ -d "crates/$a" ]; then crates+=("$a")
        elif [[ $a = inku-* ]]; then echo "no crate $a (crates/)"; exit 2
        else words+=("$a"); fi ;;
    esac
  done
  mkdir -p "$out"/passed "$out"/failed && rm -f "${out:?}"/*.txt
  # Clippy first: it finds what does not compile long before the test programs are built.
  if [ ${#words[@]} -eq 0 ]; then
    scripts/agents-map.sh --check >$out/agents.txt 2>&1 || { fail "AGENTS.md"; cat $out/agents.txt; }
    build $out/clippy.txt clippy --workspace --all-targets -- -D warnings ||
      { fail "clippy ($out/clippy.txt)"; grep -E '^(error|warning)' -A8 $out/clippy.txt | head -60; [ -n "$deep" ] || exit 1; }
  fi
  build_tests

  # What to run: a program that passed is not run again until it changes (it, its references, or the
  # script that shows windows). --deep, --strict and named tests always run.
  local dir exe name key same=0 trial='' tests args shares p
  declare -A keys=()
  in_ram tmp
  trap stop_all EXIT; trap 'exit 130' INT TERM
  while read -r dir exe; do
    name=$(basename "$dir")
    [ ${#crates[@]} -eq 0 ] || [[ " ${crates[*]} " = *" $name "* ]] || continue
    [ -z "${keys[$name]:-}" ] || name+="-$(basename "${exe%-*}")" # (a crate may have two programs)
    key=$(cat "$exe" "$dir"/testdata/* scripts/headless.sh 2>/dev/null | sha256sum | cut -d' ' -f1); keys[$name]=$key
    if [ ${#words[@]} -gt 0 ]; then start "$name" "$dir" "$exe" "${words[@]}"; continue; fi
    if [ -z "$deep$strict" ] && [ "$key" = "$(cat "$out/passed/$name" 2>/dev/null)" ]; then same=$((same + 1)); continue; fi
    if [ "$name" = inku-render ]; then # (its tests take turns on one GTK thread: several processes share them)
      mapfile -t tests < <("$exe" --list 2>/dev/null | sed -n 's/: test$//p')
      shares=4
      for ((p = 0; p < shares && p < ${#tests[@]}; p++)); do
        args=(); for ((i = p; i < ${#tests[@]}; i += shares)); do args+=("${tests[i]}"); done
        start "$name.$p" "$dir" "$exe" --exact "${args[@]}"
      done
    elif [ "$name" = inku-refs ] && [ -z "$deep" ]; then
      trial=1; start "$name" "$dir" "$exe" --skip window::trial::trial
    else start "$name" "$dir" "$exe"; fi
  done < <(programs)

  # Watch them: at the first failure the rest get 2 s to fail too, then all are stopped (--deep: every
  # failure is wanted, all run to their end). Whatever takes longer than the limit hangs.
  local begun=$SECONDS limit=120 left end='' stopped=''
  [ -z "$deep" ] || limit=900
  declare -A codes=()
  while :; do
    left=0
    for i in "${!pids[@]}"; do
      [ -z "${codes[$i]:-}" ] || continue
      if kill -0 "${pids[$i]}" 2>/dev/null; then left=$((left + 1)); continue; fi
      wait "${pids[$i]}"; codes[$i]=$?
      [ "${codes[$i]}" = 0 ] || end=${end:-$((SECONDS + 2))}
    done
    [ $left -gt 0 ] || break
    if [ -z "$end" ] && grep -qsaE '\.\.\. FAILED' $out/inku*.txt; then end=$((SECONDS + 2)); fi
    if [ -z "$deep" ] && [ -n "$end" ] && [ $SECONDS -ge "$end" ]; then stopped=failure; break; fi
    if [ $((SECONDS - begun)) -ge $limit ]; then stopped=hang; break; fi
    sleep 0.1
  done
  stop_all

  local code n
  declare -A wrong=() failed=()
  for i in "${!pids[@]}"; do
    name=${names[$i]} code=${codes[$i]:-stopped}
    if grep -qaE '\.\.\. FAILED' "$out/$name.txt"; then code=failed; fi
    [ "$code" = 0 ] && continue
    wrong[${name%.*}]=1
    if [ "$code" != stopped ]; then
      failed[${name%.*}]=1; fail "tests of $name ($out/$name.txt)"; explain "$out/$name.txt"
    elif [ $stopped = hang ]; then
      fail "tests of $name hang: not done after $limit s ($out/$name.txt)"
      grep -a 'has been running for over' "$out/$name.txt" || tail -5 "$out/$name.txt"
    fi
  done
  [ "$stopped" != failure ] || echo "stopped there: $left test programs had not finished"

  gpu_faults $since
  # Remember what passed whole, and how often the very same program failed.
  for name in "${!failed[@]}"; do
    read -r key n < <(cat "$out/failed/$name" 2>/dev/null; echo)
    [ "$key" = "${keys[$name]}" ] || n=0
    echo "${keys[$name]} $((n + 1))" >"$out/failed/$name"
    [ "$n" = 0 ] || echo "$name failed before too ($n times) and nothing changed since: do not run it again, change something or look closer"
  done
  if [ ${#words[@]} -eq 0 ]; then
    for name in "${names[@]%.*}"; do
      [ -z "${wrong[$name]:-}" ] || continue
      grep -qsa '^SKIPPED ' "$out/$name.txt" "$out/$name".[0-9].txt || echo "${keys[$name]}" >"$out/passed/$name"
    done
  fi

  local passed skipped said
  passed=$(cat $out/*.txt | grep -aoE 'test result: .*' | sed -n 's/.* \([0-9]*\) passed.*/\1/p' | awk '{n += $1} END {print n + 0}')
  skipped=$(cat $out/*.txt | grep -a '^SKIPPED ' | cut -d' ' -f2 | sort -u | wc -l)
  if [ "$skipped" -gt 0 ]; then
    echo "SKIPPED $skipped tests did not test anything here:"
    cat $out/*.txt | grep -a '^SKIPPED ' | sort -u | sed 's/^SKIPPED [^ ]*: //' | sort | uniq -c
  fi
  if [ ${#words[@]} -gt 0 ] && [ "$passed" = 0 ] && [ $bad = 0 ]; then fail "no test has '${words[*]}' in its name"; fi
  if [ $bad = 0 ]; then
    said="$((passed - skipped)) tests passed, $skipped skipped"
    [ ${#words[@]} -gt 0 ] || said="clippy clean, $said"
    [ $same = 0 ] || said+=", $same crates unchanged since they passed"
    [ -z "$trial" ] || said+=", the references window's trial not run (--deep runs it)"
    echo "ok: $said, in $((SECONDS - started)) s ($out/)"
  else echo "FAILED, in $((SECONDS - started)) s ($out/)"; fi # (last, for who sees only the end)
  exit $bad
}

# The test programs of the last build: "folder program" each.
programs() { sed -n 's|^{"reason":"compiler-artifact".*"manifest_path":"\([^"]*\)/Cargo.toml".*"executable":"\([^"]*\)".*|\1 \2|p' $out/build.txt | sort -u; }
build_tests() {
  mkdir -p $out
  # (Always the whole workspace: with -p, cargo picks other features and builds wgpu and all above it again.)
  build $out/build.txt test --workspace --no-run --message-format=json-render-diagnostics && return
  fail "build ($out/build.txt)"; grep -v '^{' $out/build.txt | grep -E '^error' -A12 | head -60; exit 1
}

shader() {
  local rev=HEAD tuned=${XDG_DATA_HOME:-$HOME/.local/share}/inku/music-background.conf
  if git rev-parse --verify --quiet "${1:-}^{commit}" >/dev/null; then rev=$1; shift; fi
  build_tests
  [ ! -e "$tuned" ] || set -- "tuned=$tuned" "$@"
  INKU_SOUND_SHOW="/dev/null - 2b2d42,ef476f 560x380 4,7,10 scale=2 against=$rev $*" \
    "$(programs | sed -n 's/.* \(.*inku_backdrop-[^/]*\)$/\1/p')" --ignored --exact show::sound_show --nocapture >$out/shader.txt 2>&1 || { fail "($out/shader.txt)"; tail -5 $out/shader.txt; }
  grep -E '^(AGAINST|  all|  pass)' $out/shader.txt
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
  local base=${XDG_CACHE_HOME:-$HOME/.cache}/inku/bench-base/target dirs=() d answer old='' yes='' then="The next builds start from nothing."
  for d in "$@"; do case $d in --old) old=1 ;; --yes) yes=1 ;; *) usage ;; esac; done
  for d in target/debug target/release "$base"; do [ -d "$d" ] && dirs+=("$d"); done
  if [ -n "$old" ] && [ ${#dirs[@]} -gt 0 ]; then
    then="A crate not built since then is built again."
    mapfile -d '' -t dirs < <(find "${dirs[@]}" -mindepth 2 -maxdepth 2 \( -path '*/deps/*' -o -path '*/incremental/*' \) \( -name 'inku*' -o -name 'libinku*' \) -mtime +2 -print0)
  fi
  [ ${#dirs[@]} -gt 0 ] || { echo "nothing to delete"; exit 0; }
  if [ -n "$old" ]; then echo "${#dirs[@]} old files and folders, $(printf '%s\0' "${dirs[@]}" | du -ch --files0-from=- | tail -1 | cut -f1)"; else du -sh "${dirs[@]}"; fi
  if [ -z "$yes" ]; then
    read -rp "Delete these build caches? $then [y/N] " answer
    [ "$answer" = y ] || { echo "nothing deleted"; exit 0; }
  fi
  printf '%s\0' "${dirs[@]}" | xargs -0 rm -rf
}

case "${1:-}" in
  try | live | narrow | pace) . scripts/run-app.sh; cmd=$1; shift; "$cmd" "$@" ;;
  check | shader | log | report | clean) cmd=$1; shift; "$cmd" "$@" ;;
  *) usage ;;
esac
