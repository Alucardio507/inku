# Sourced by dev.sh: the app itself, on a screen of its own out of sight (headless.sh), given real input
# (crates/inku-hands). `try` runs it once, `live` keeps it open between commands, `narrow` compares runs,
# `pace` counts pictures on KWin.
screen=2560x1440 # headless.sh's
. scripts/headless.sh

# ---- the app and what it says ----

# Its arguments, sorted: sets program, envs, open, actions, secs, keep, in.
sort_out() {
  local a
  program=inku envs=() open=() actions=() secs='' keep='' in=''
  for a in "$@"; do
    case $a in
      --keep) keep=1 ;;
      --in=*) in=${a#--in=} ;; # (narrow: a folder of its own, already built)
      app:*) program=${a#app:} ;;
      open:*) open+=("$(realpath "${a#open:}")") ;;
      [a-z]*:*) actions+=("$a") ;;
      [A-Z]*=*) envs+=("$a") ;;
      *[!0-9]* | '') usage ;;
      *) secs=$a ;;
    esac
  done
}

build_app() {
  build target/run-build.txt build --workspace --bin inku --bin inku-refs --bin inku-hands || { echo "FAIL build"; grep -E '^error' -A12 target/run-build.txt | head -40; exit 1; }
}

close_app() {
  [ -z "${app:-}" ] || kill -KILL "$app" 2>/dev/null
  [ -z "${hands:-}" ] || kill "$hands" 2>/dev/null
  headless_stop
}

# Open it in the folder $1 and wait for its window. Sets app and hands (process ids), home, state, grim.
open_app() {
  home=$1 state=$1/cache/inku/state.txt
  mkdir -p "$home"/{config,cache,data} && mkfifo "$home/say"
  echo "app.diagnostic_log = true" >"$home/config/inku"
  grim=$(tool grim grim)
  headless_start 60 || exit 1
  trap close_app EXIT; trap 'exit 130' INT TERM
  # (The Wayland library is loaded at run time: GTK brings it for the app, nobody for the hands.)
  env "${headless_env[@]}" LD_LIBRARY_PATH="$(pkg-config --variable=libdir wayland-client):${LD_LIBRARY_PATH:-}" target/debug/inku-hands $screen <>"$home/say" >"$home/hands.txt" 2>&1 &
  hands=$!
  for _ in $(seq 50); do grep -qs ready "$home/hands.txt" && break; sleep 0.1; done
  grep -qs ready "$home/hands.txt" || { echo "FAIL no virtual mouse and keyboard:"; cat "$home/hands.txt"; exit 1; }
  # (Without portals: the desktop's own would open their file choosers on the user's screen.)
  env "${headless_env[@]}" GDK_BACKEND=wayland GDK_DEBUG=no-portals XDG_CONFIG_HOME="$home/config" XDG_CACHE_HOME="$home/cache" XDG_DATA_HOME="$home/data" \
    "${envs[@]}" "target/debug/$program" "${open[@]}" >"$home/output.txt" 2>&1 &
  app=$!
  for _ in $(seq 100); do
    kill -0 "$app" 2>/dev/null || return 1
    "${headless_msg[@]}" -t get_tree 2>/dev/null | grep -q '"app_id": "' && { sleep 0.5; return; }
    sleep 0.1
  done
  echo "FAIL no window came in 10 s"; bad=1
}

act() { # actions
  local a n
  for a in "$@"; do
    n=$(wc -l <"$home/hands.txt")
    kill -0 "$hands" 2>/dev/null || { echo "FAIL the virtual mouse and keyboard are gone ($home/hands.txt)"; bad=1; return 1; }
    printf '%s\n' "$a" >"$home/say"
    for _ in $(seq 300); do [ "$(wc -l <"$home/hands.txt")" -gt "$n" ] && break; sleep 0.05; done
    n=$(tail -1 "$home/hands.txt"); [ "$n" = "ok $a" ] || { echo "FAIL $n"; bad=1; return 1; }
  done
}

# Warnings and errors in its log, panics in the terminal: one line for each kind.
problems() { cat "$home"/cache/inku/inku-*.log "$home/output.txt" 2>/dev/null | grep -aE '^\+[0-9.]+s +(WARN|ERROR)|panicked at'; }

picture() { env "${headless_env[@]}" "$grim" "$1" 2>/dev/null; }

# Watch it: until nothing new was said for $1 tenths of a second, or $2 tenths passed ($3: exactly that long).
# After a problem more often follow, that tell what is wrong: until no new kind came for 2 s, 8 s at most.
# Known problems ($4, a count) are no news. Sets why.
watch() {
  local quiet=$1 most=$2 whole=$3 known=$4 at=0 last=0 said='' now_said n seen=$4 first=''
  why="$((most / 10)) s"
  while [ $at -lt "$most" ] || [ -n "$first" ]; do
    kill -0 "$app" 2>/dev/null || { why="it ended by itself"; return; }
    n=$(problems | wc -l)
    if [ "$n" -gt "$known" ] && [ -z "$first$keep" ]; then first=$at; picture "$home/problem.png"; fi
    if [ "$n" -gt "$seen" ]; then seen=$n last=$at; fi
    if [ -n "$first" ]; then
      if [ $((at - last)) -ge 20 ] || [ $((at - first)) -ge 80 ]; then why="a problem, and what followed it"; return; fi
    else
      now_said=$(cat "$home/output.txt" "$home"/cache/inku/inku-*.log 2>/dev/null | wc -c)
      [ "$now_said" = "$said" ] || { said=$now_said last=$at; }
      if [ -z "$whole" ] && [ $((at - last)) -ge "$quiet" ]; then why="nothing new"; return; fi
    fi
    sleep 0.2; at=$((at + 2))
  done
}

# Have it write its state now. 1: its UI thread does not answer.
ask() {
  rm -f "$state"; kill -USR1 "$app" 2>/dev/null || return 1
  for _ in $(seq 60); do [ -s "$state" ] && return; sleep 0.05; done
  return 1
}

# Where every thread of a frozen app is.
stacks() {
  "$(tool eu-stack elfutils)" -s -p "$app" >"$home/stacks.txt" 2>&1
  echo "its first thread (all: $home/stacks.txt):"; sed -n '/^TID/,/^TID/p' "$home/stacks.txt" | head -40 | cut -c1-200
}

# ---- once ----

try() {
  local program envs open actions secs keep in app hands home state grim why code
  sort_out "$@"
  [ -n "$in" ] || { build_app; in=target/try; in_ram try; }
  open_app "$PWD/$in" && act "${actions[@]}" && watch 20 "$((${secs:-10} * 10))" "$secs" 0
  if kill -0 "$app" 2>/dev/null; then
    picture "$home/window.png"
    ask || { echo "FAIL it is frozen: the UI thread did not answer in 3 s"; bad=1; stacks; }
    # (Closed as a user would, so its log is whole; killed if it asks something first.)
    "${headless_msg[@]}" kill >/dev/null 2>&1
    for _ in $(seq 20); do kill -0 "$app" 2>/dev/null || break; sleep 0.1; done
    echo "closed after ${why:-the failure}"
  else wait "$app"; code=$?; echo "FAIL it ended by itself, exit $code"; bad=1; fi
  if problems >/dev/null; then
    [ -n "$keep" ] || bad=1
    echo "FAIL problems (what came first is the likely cause, the rest may only follow from it):"; problems | cut -c1-400 | head -12
  fi
  echo "== terminal"; grep -avE '^(MESA|WARNING: radv)' "$home/output.txt" | head -40
  echo "== log"; cat "$home"/cache/inku/inku-*.log 2>/dev/null | cut -c1-600
  ls "$home"/{window,problem}.png "$home"/cache/inku/gpu-report-* 2>/dev/null
  exit $bad
}

# ---- kept open ----

live_home=$PWD/target/live
# (What the session is made of, for the commands that come later.)
session() { [ -s "$live_home/session" ] && . "$live_home/session" && kill -0 "$host" 2>/dev/null; }

# In the background: owns the screen, the app and the hands until told to stop, or unused for 10 min.
live_host() {
  local program envs open actions secs keep in
  sort_out "$@"
  open_app "$live_home" || { echo "FAIL it ended before it had a window"; exit 1; }
  touch "$home/used"
  host=$$; declare -p host app hands home state grim headless_env headless_msg | sed 's/^declare [^ ]* //' >"$home/session.new"
  mv "$home/session.new" "$home/session"
  while [ $(($(date +%s) - $(stat -c %Y "$home/used"))) -lt 600 ]; do sleep 1; done
}

# What there is to see: new problems, what changed in its state, its picture.
look() {
  local known=$1 n
  if ! kill -0 "$app" 2>/dev/null; then
    echo "FAIL it ended by itself:"; bad=1; tail -20 "$home/output.txt" | cut -c1-400; problems | tail -5 | cut -c1-400; return
  fi
  picture "$home/window.png"
  mv -f "$state" "$home/before.txt" 2>/dev/null || : >"$home/before.txt"
  if ! ask; then echo "FAIL it is frozen: the UI thread did not answer in 3 s"; bad=1; stacks; return; fi
  n=$(problems | wc -l)
  if [ "$n" -gt "$known" ]; then echo "FAIL new problems (the first is the likely cause; $home/problem.png is that moment):"; problems | tail -n +$((known + 1)) | cut -c1-400 | head -12; bad=1; fi
  echo "== new in its state (all of it: $state)"
  diff --changed-group-format='%>' --unchanged-group-format='' "$home/before.txt" "$state" | grep -vE '^(summary|peak |gpu_device|$)' | cut -c1-400 | head -40
  echo "$home/window.png"
}

live() {
  local host app hands home state grim keep='' why known
  case ${1:-} in
    start)
      shift; session && { echo "one is open already (live stop closes it)"; exit 2; }
      build_app
      in_ram live
      setsid "$0" live --host "$@" >"$live_home/host.txt" 2>&1 </dev/null &
      for _ in $(seq 250); do [ -s "$live_home/session" ] && break; kill -0 $! 2>/dev/null || break; sleep 0.1; done
      session || { echo "FAIL it did not start:"; cat "$live_home/host.txt"; tail -20 "$live_home/output.txt" 2>/dev/null; exit 1; }
      watch 10 50 '' 0; ask; look 0 ;;
    --host) shift; live_host "$@"; exit ;;
    stop)
      session || { echo "none is open"; exit 0; }
      kill "$host"; for _ in $(seq 50); do kill -0 "$host" 2>/dev/null || break; sleep 0.1; done
      rm -f "$live_home/session"; echo "closed (its files stay in $live_home)" ;;
    *)
      session || { echo "none is open: scripts/dev.sh live start"; exit 2; }
      touch "$home/used"
      known=$(problems | wc -l)
      # (Its facts are a second old at most: what an action did is in them after that.)
      act "$@" && watch 12 50 '' "$known"
      look "$known"; touch "$home/used" ;;
  esac
  exit $bad
}

# ---- how many pictures a second ----

pace() {
  local a n=0 hz=240 at=0 size=2560x1440 envs=() bins=() bin home app file busy
  for a in "$@"; do
    case $a in
      hz:*) hz=${a#hz:} ;;
      at:*) at=${a#at:} ;;
      size:*) size=${a#size:} ;;
      bin:*) bins+=("$(realpath "${a#bin:}")") ;;
      [A-Z]*=*) envs+=("$a") ;;
      *) usage ;;
    esac
  done
  [ ${#bins[@]} -gt 0 ] || { build_app; bins=("$PWD/target/debug/inku"); }
  in_ram pace
  kwin_rules=$(printf '[General]\ncount=1\nrules=1\n[1]\nwmclass=.*\nwmclassmatch=3\ntypes=1\nposition=%s,0\npositionrule=2\nsize=%s\nsizerule=2' "$at" "${size/x/,}")
  kwin_start 2560x1440 "$hz" || exit 1
  trap 'kill "${app:-}" 2>/dev/null; headless_stop' EXIT; trap 'exit 130' INT TERM
  for bin in "${bins[@]}"; do
    home=$PWD/target/pace/$((++n)); mkdir -p "$home"/{config,cache,data/inku}
    { grep -vE '^app\.(diagnostic_log|react_to_sound|animate_unfocused) ' "${XDG_CONFIG_HOME:-$HOME/.config}/inku" 2>/dev/null
      printf 'app.%s = true\n' diagnostic_log react_to_sound animate_unfocused; } >"$home/config/inku"
    cp "${XDG_DATA_HOME:-$HOME/.local/share}/inku/music-background.conf" "$home/data/inku/" 2>/dev/null
    env "${headless_env[@]}" GDK_BACKEND=wayland GDK_DEBUG=no-portals XDG_CONFIG_HOME="$home/config" XDG_CACHE_HOME="$home/cache" XDG_DATA_HOME="$home/data" \
      INKU_SOUND=demo "${envs[@]}" "$bin" >"$home/output.txt" 2>&1 &
    app=$! busy=()
    for _ in $(seq 60); do
      sleep 0.5; kill -0 "$app" 2>/dev/null || { echo "FAIL it ended by itself: $(tail -3 "$home/output.txt")"; bad=1; break; }
      busy+=("$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | sort -n | tail -1)")
      grep -qsF pictures/s "$home"/cache/inku/inku-*.log && break
    done
    kill "$app" 2>/dev/null; wait "$app" 2>/dev/null
    file=$(ls "$home"/cache/inku/inku-*.log 2>/dev/null | head -1)
    a=$(grep -oE '[0-9]+ pictures/s' "$file" | tail -1)
    [ -n "$a" ] || { echo "FAIL the living background said nothing in 30 s"; bad=1; }
    echo "${a:-?} (GPU busy $(printf '%s\n' "${busy[@]}" | sort -n | sed -n "$((${#busy[@]} / 2 + 1))p") %) $bin"
    grep -E '^\+[0-9.]+s +(WARN|ERROR|PERF)' "$file" | grep -v 'accessibility bus' | cut -c1-300 | sed 's/^/   /'
  done
  echo "(logs: target/pace/*/cache/inku/)"
  exit $bad
}

# ---- which part is it ----

narrow() {
  local program envs open actions secs keep in flags f i base again said
  sort_out "$@"
  mapfile -t flags < <(sed -n 's/.*Flag::new("\(INKU_[A-Z_]*\)".*/\1/p' crates/inku-diag/src/flags.rs; printf '%s\n' INKU_GPU_CANVAS INKU_GPU_FENCE)
  build_app
  in_ram narrow
  # The first problem of a run, without its time and numbers.
  first() { sed -n '/^FAIL/{s/^FAIL problems.*//;/^$/n;p;q}' "target/narrow/$1.txt" | sed -E 's/^\+[0-9.]+s +//; s/0x[0-9a-f]+|[0-9]+(\.[0-9]+)?/#/g' | cut -c1-160; }
  # (Three at a time: more would slow each other down and change what happens.)
  i=0
  for f in as-it-is as-it-is-again "${flags[@]}"; do
    "$0" try --in="target/narrow/$f" "$@" $([[ $f = INKU* ]] && echo "$f=0") >"target/narrow/$f.txt" 2>&1 &
    i=$((i + 1)); [ $((i % 3)) -ne 0 ] || wait
  done
  wait
  base=$(first as-it-is) again=$(first as-it-is-again)
  if [ -z "$base$again" ]; then echo "no problem shows in its log. If it shows in the picture, compare target/narrow/*/window.png"; exit 0; fi
  echo "as it is: ${base:-no problem}"
  [ "$base" = "$again" ] || { echo "it comes and goes (again: ${again:-no problem}): do not trust what follows from one run"; }
  for f in "${flags[@]}"; do
    said=$(first "$f")
    if [ -z "$said" ]; then echo "GONE with $f=0"; elif [ "$said" = "$base" ]; then echo "same with $f=0"; else echo "other with $f=0: $said"; fi
  done
  echo "(each run: target/narrow/<name>.txt, its pictures in target/narrow/<name>/)"
  exit 1
}
