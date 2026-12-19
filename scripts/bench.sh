#!/usr/bin/env bash
# inku benchmark front door: build, pin, run N times (interleaved A/B), compare, print only the
# verdict. Everything else (reports, results.tsv, per-frame tables, screenshots, diffs, logs)
# goes to a session directory whose path is printed last. Run from anywhere.
#
#   scripts/bench.sh [options] [scenarios]      scenarios: groups/names/prefix* (default quick)
#     -r N          runs per side (default 3; 3+ a side is needed for a certain WORSE/better)
#     -u            uncapped (offscreen, no vsync: the app's own cost)
#     -U            both: capped and uncapped, compared separately
#     -c HZ         the rate capped runs are paced at (default 240): the app paces its own frames,
#                   offscreen at a fixed window size (INKU_BENCH_SIZE, default 2560x1440), so any
#                   screen gives the same numbers
#     -i PATH       start scenarios from a picture, or each from the next picture of a folder
#                   (INKU_BENCH_IMAGE; JPEG XL, PNG, JPEG): real artwork instead of the synthetic drawing
#     -b REV        A/B: base = git REV (e.g. HEAD, main~3), built in a cached worktree;
#                   new = the working tree (uncommitted changes included)
#     -B 'K=V ..'   A/B of settings: env for the base side only (same binary unless -b)
#     -N 'K=V ..'   env for the new side only
#     -e 'K=V ..'   env for both sides (e.g. INKU_BENCH_VERIFY_FRAMES=1)
#     -f            per-frame tables (frames/*.tsv) in every run
#     -o DIR        session directory (default ~/.cache/inku/bench/<time>; `latest` links to it)
#     -n            no build (use target/release/inku as it is)
#     -P            no CPU pinning (default: pinned to the fastest cores on hybrid CPUs)
#     -D            on the desktop: the app's window on your screen (default: headless, in a sway of
#                   its own on the GPU's render node, nothing shown; needs sway or nix)
#     -w            with -D: wake the screens first if they are off (KDE); else a dark screen is an error
#     -l            list scenarios and groups, then quit
#     -p            plan only: what would run and roughly how long, then quit
# Exit: 0 ok; 1 a run failed, or the comparison found FAIL / WORSE / differing screenshots;
#       2 bad usage or build failure; 4 no frames (screens off, window hidden).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD

runs=3 modes=capped base_rev="" base_env="" new_env="" both_env="" frames=0 out="" build=1 pin=1 wake=0 cap=240 image="" headless=1
while getopts "r:uUc:i:b:B:N:e:fo:nPDwlph" opt; do
  case $opt in
    r) runs=$OPTARG ;;
    u) modes=uncapped ;;
    U) modes="capped uncapped" ;;
    c) cap=$OPTARG ;;
    i) image=$(realpath "$OPTARG") || exit 2 ;;
    b) base_rev=$OPTARG ;;
    B) base_env=$OPTARG ;;
    N) new_env=$OPTARG ;;
    e) both_env=$OPTARG ;;
    f) frames=1 ;;
    o) out=$OPTARG ;;
    n) build=0 ;;
    P) pin=0 ;;
    D) headless=0 ;;
    w) wake=1 ;;
    l) list=1 ;;
    p) plan=1 ;;
    h | *) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
scenarios=$(IFS=,; echo "${*:-quick}") # several arguments = one comma-separated list
ab=0; [ -n "$base_rev$base_env$new_env" ] && ab=1

die() { echo "bench: $*" >&2; exit 2; }
cargo_cmd() { if command -v cargo >/dev/null; then cargo "$@"; else nix develop -c cargo "$@"; fi; }

# --- the new binary -----------------------------------------------------------------------
NEW_BIN=$ROOT/target/release/inku
if [ $build = 1 ]; then
  log=$(mktemp)
  if ! cargo_cmd build --release >"$log" 2>&1; then
    grep -E '^(error|warning: unused)' -A8 "$log" | head -60 >&2
    rm -f "$log"; die "build failed"
  fi
  rm -f "$log"
fi
[ -x "$NEW_BIN" ] || die "no $NEW_BIN (build it, or drop -n)"
[ "${list:-0}" = 1 ] && exec env INKU_BENCH=list "$NEW_BIN"

# --- what runs and how long -----------------------------------------------------------------
planout=$(INKU_BENCH=$scenarios INKU_BENCH_PLAN=1 "$NEW_BIN" 2>&1) || { echo "$planout" >&2; exit 2; }
per_run=$(sed -n '1s/.*about \([0-9]*\) s.*/\1/p' <<<"$planout")
sides=1; [ $ab = 1 ] && sides=2
nmodes=$(wc -w <<<"$modes")
total_runs=$((runs * sides * nmodes))
est=$(( (per_run + 3) * total_runs ))
if [ "${plan:-0}" = 1 ]; then
  echo "$planout"
  echo "session: $total_runs runs ($runs a side x $sides side(s) x $nmodes mode(s)), about $((est / 60)) min $((est % 60)) s"
  exit 0
fi

# --- the base binary (A/B against a commit): built once per commit, cached -------------------
BASE_BIN=$NEW_BIN
if [ -n "$base_rev" ]; then
  sha=$(git rev-parse --verify --quiet "$base_rev^{commit}") || die "unknown revision $base_rev"
  cache=${XDG_CACHE_HOME:-$HOME/.cache}/inku/bench-base
  BASE_BIN=$cache/bin/inku-$sha
  if [ ! -x "$BASE_BIN" ]; then
    echo "bench: building base ${sha:0:10} (once; cached in $cache) ..."
    wt=$cache/worktree
    mkdir -p "$cache/bin"
    if [ -e "$wt/.git" ]; then
      git -C "$wt" checkout --quiet --detach "$sha" || die "worktree checkout failed"
    else
      git worktree add --quiet --detach "$wt" "$sha" || die "git worktree add failed"
    fi
    log=$cache/build.log
    if ! (cd "$wt" && CARGO_TARGET_DIR=$cache/target cargo_cmd build --release >"$log" 2>&1); then
      grep -E '^error' -A8 "$log" | head -40 >&2; die "base build failed (log: $log)"
    fi
    cp "$cache/target/release/inku" "$BASE_BIN"
  fi
  # (An older base ignores options it does not know: its side would measure something else.)
  # (Paced capped runs: a base from before them would measure at the display refresh.)
  case " $modes " in *" capped "*) grep -qa "INKU_BENCH_SIZE" "$BASE_BIN" || die "base ${base_rev} has no paced capped runs: A/B against a commit that has them, or -u" ;; esac
  for v in ${image:+INKU_BENCH_IMAGE}; do
    grep -qa "$v" "$BASE_BIN" || die "base ${base_rev} does not know $v (-i): A/B against a commit that has it"
  done
fi

# --- the machine ----------------------------------------------------------------------------
pin_cmd=()
if [ $pin = 1 ] && command -v taskset >/dev/null; then
  fast=$(for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do
    c=${f#/sys/devices/system/cpu/cpu}; echo "${c%%/*} $(cat "$f")"; done 2>/dev/null | sort -k2,2n -k1,1n |
    awk '{f[$1]=$2; if ($2>m) m=$2} END {for (c in f) if (f[c]==m) print c}' | sort -n |
    awk 'NR==1 {s=p=$1; next} $1==p+1 {p=$1; next} {o=o (s==p ? s : s "-" p) ","; s=p=$1} END {if (NR) print o (s==p ? s : s "-" p)}')
  all=$(nproc --all)
  nfast=$(for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do cat "$f"; done 2>/dev/null | sort -n | uniq -c | tail -1 | awk '{print $1}')
  [ -n "$fast" ] && [ "${nfast:-$all}" -lt "$all" ] && pin_cmd=(taskset -c "$fast")
fi
# Headless: a sway of its own (the headless backend, rendering on the GPU's render node, so the
# GPU canvas runs as on a screen), the runs' windows in it: nothing shows on the user's screens.
display_env=()
if [ $headless = 1 ]; then
  sway_bin=$(command -v sway || true)
  [ -n "$sway_bin" ] || sway_bin=$(nix build --no-link --print-out-paths nixpkgs#sway 2>/dev/null | tail -1)/bin/sway
  [ -x "$sway_bin" ] || die "no sway for headless runs (install it, or -D to run on the desktop)"
  render=$(ls /dev/dri/renderD* 2>/dev/null | head -1)
  [ -n "$render" ] || die "no GPU render node for headless runs (-D to run on the desktop)"
  hl=$(mktemp -d); chmod 700 "$hl"
  printf 'output * mode 2560x1440@%sHz\n' "$cap" >"$hl/config"
  # (In a session of its own: nixpkgs' sway is a wrapper, and the whole group must go at the end.)
  setsid env -i HOME="$HOME" PATH="$PATH" XDG_RUNTIME_DIR="$hl" WLR_BACKENDS=headless WLR_RENDERER=vulkan \
    WLR_RENDER_DRM_DEVICE="$render" WLR_LIBINPUT_NO_DEVICES=1 "$sway_bin" -c "$hl/config" >"$hl/sway.log" 2>&1 &
  sway_pid=$!
  trap 'kill -- -$sway_pid 2>/dev/null; wait $sway_pid 2>/dev/null; rm -rf "$hl"' EXIT
  for _ in $(seq 50); do [ -S "$hl/wayland-1" ] && break; sleep 0.1; done
  [ -S "$hl/wayland-1" ] || die "headless sway did not start ($(tail -3 "$hl/sway.log")); -D to run on the desktop"
  display_env=(XDG_RUNTIME_DIR="$hl" WAYLAND_DISPLAY=wayland-1)
elif command -v kscreen-doctor >/dev/null; then
  if timeout 5 kscreen-doctor --dpms show 2>/dev/null | grep -q ': off'; then
    if [ $wake = 1 ]; then
      timeout 5 kscreen-doctor --dpms on >/dev/null 2>&1; sleep 2
    else
      echo "bench: the screens are off (DPMS): the compositor draws no frames, nothing can be measured." >&2
      echo "       rerun with -w to wake them, or wake them yourself (kscreen-doctor --dpms on)." >&2
      exit 4
    fi
  fi
fi

# --- the session ----------------------------------------------------------------------------
stamp=$(date +%Y%m%d-%H%M%S)
session=${out:-${XDG_CACHE_HOME:-$HOME/.cache}/inku/bench/$stamp}
mkdir -p "$session" || die "cannot create $session"
[ -z "$out" ] && ln -sfn "$session" "$(dirname "$session")/latest"
{
  echo "scenarios: $scenarios"; echo "runs a side: $runs; modes: $modes"; echo "pin: ${pin_cmd[*]:-none}"
  echo "display: $([ $headless = 1 ] && echo "headless sway on $render" || echo desktop)"
  echo "new: $NEW_BIN ($(git describe --always --dirty --abbrev=10 --exclude='*' 2>/dev/null)) env: $both_env $new_env"
  [ $ab = 1 ] && echo "base: $BASE_BIN (${base_rev:-same binary}) env: $both_env $base_env"
} >"$session/session.txt"
echo "bench: $total_runs runs of '$scenarios' (about $((est / 60)) min $((est % 60)) s)${pin_cmd:+, pinned to cpus ${pin_cmd[2]}} -> $session"

failed=0
run_one() { # side mode index
  local side=$1 mode=$2 i=$3 bin=$NEW_BIN envs="$both_env $new_env"
  [ "$side" = base ] && bin=$BASE_BIN envs="$both_env $base_env"
  local dir=$session/$mode/$side/r$i
  mkdir -p "$dir"
  local unc="" hz=$cap; [ "$mode" = uncapped ] && unc=1 hz=""
  local t0=$SECONDS
  # (INKU_BENCH_OUT/SHOTS too, so older base builds without INKU_BENCH_DIR write the same layout.)
  # shellcheck disable=SC2086
  env "${display_env[@]}" $envs INKU_BENCH="$scenarios" INKU_BENCH_DIR="$dir" INKU_BENCH_OUT="$dir/report.txt" INKU_BENCH_SHOTS="$dir/shots" \
    INKU_BENCH_UNCAPPED=$unc INKU_BENCH_HZ=$hz INKU_BENCH_IMAGE="$image" INKU_BENCH_BRIEF=1 INKU_BENCH_FRAMES=$frames \
    timeout $((per_run * 3 + 120)) "${pin_cmd[@]}" "$bin" >"$dir/stdout.txt" 2>"$dir/stderr.txt"
  local code=$?
  if [ $code = 0 ]; then
    printf '.'
  else
    printf '\nbench: %s %s r%s exited %s after %ss: %s\n' "$mode" "$side" "$i" "$code" $((SECONDS - t0)) \
      "$(grep -hE 'inku bench:|FAILED|panicked' "$dir/stderr.txt" "$dir/stdout.txt" 2>/dev/null | grep -v 'report ' | head -3 | cut -c1-400)"
    failed=1
    [ $code = 4 ] && { echo "bench: no frames from the compositor; stopping." >&2; exit 4; }
  fi
}
for mode in $modes; do
  for i in $(seq 1 "$runs"); do
    # ABBA order: a slow drift of the machine hits both sides alike.
    if [ $ab = 1 ] && [ $((i % 2)) = 0 ]; then order="new base"; elif [ $ab = 1 ]; then order="base new"; else order=new; fi
    for side in $order; do run_one "$side" "$mode" "$i"; done
  done
done
echo

# --- the verdict ----------------------------------------------------------------------------
verdict=0
for mode in $modes; do
  [ "$nmodes" -gt 1 ] && echo "== $mode"
  if [ $ab = 1 ]; then spec="$session/$mode/base,$session/$mode/new"; else spec="$session/$mode/new"; fi
  INKU_BENCH_COMPARE=$spec "$NEW_BIN" 2>&1 | tee "$session/$mode/compare.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || verdict=1
done
extra=""; [ $frames = 1 ] && extra=", frames/"
echo "session: $session  (per run: <mode>/<side>/rN/ report.txt, results.tsv, stdout/stderr.txt$extra; shots/ and diff/ when taken)"
[ $failed = 1 ] && exit 1
exit $verdict
