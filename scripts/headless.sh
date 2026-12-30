# Sourced by bench.sh and dev.sh: a sway of our own (the headless backend, rendering on the GPU's render
# node, so the GPU canvas runs as on a screen) for windows that must not show on the user's screens.
#   headless_start HZ    starts it (it ends with the script); then run programs with
#                        env "${headless_env[@]}" program
#   kwin_start WxH HZ[,HZ]   the same with KDE's KWin, one screen for each rate, side by side. For how frames are paced and
#                        shown only: it takes no input from inku-hands and gives no pictures, so headless_msg is not set. Needs KWin, or nix
# fast_cores: see there. headless_start sets headless_env, headless_render and headless_msg (swaymsg to it). Needs sway, or nix to fetch it.
# A program of the machine, or else of a nix package. (NixOS' wrappers have privileges, and drop the environment for them.)
tool() {
  type -aP "$1" | grep -v /wrappers/ | head -1 | grep . && return
  # (Of its parts, the one that has it: the first may be the manual.)
  nix build --no-link --print-out-paths "nixpkgs#$2" 2>/dev/null | sed "s|\$|/bin/$1|" | xargs -r ls 2>/dev/null | head -1
}
# The CPUs as fast as the fastest (0,1,2..), for measuring on the same ones each time; nothing if all are.
fast_cores() {
  grep -H . /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq 2>/dev/null | sed -E 's|.*/cpu([0-9]+)/.*:|\1 |' | sort -n |
    awk '{ cpu[NR] = $1; hz[NR] = $2; if ($2 > most) most = $2 }
      END { for (i = 1; i <= NR; i++) if (hz[i] == most) { list = list (n++ ? "," : "") cpu[i] } if (n < NR) print list }'
}
headless_stop() { kill -- "-$headless_pid" 2>/dev/null; wait "$headless_pid" 2>/dev/null; rm -rf "${headless_dir:?}" 2>/dev/null || { sleep 0.5; rm -rf "$headless_dir"; }; } # (its children write to it a moment longer)
headless_start() {
  local sway_bin hl
  sway_bin=$(tool sway sway)
  [ -x "$sway_bin" ] || { echo "no sway for headless runs (install it, or nix)" >&2; return 1; }
  headless_render=$(ls /dev/dri/renderD* 2>/dev/null | head -1)
  [ -n "$headless_render" ] || { echo "no GPU render node for headless runs" >&2; return 1; }
  hl=$(mktemp -d -p "${TMPDIR:-/dev/shm}"); chmod 700 "$hl"
  printf 'output * mode 2560x1440@%sHz\n' "$1" >"$hl/config"
  # (In a session of its own: nixpkgs' sway is a wrapper, and the whole group must go at the end.)
  setsid env -i HOME="$HOME" PATH="$PATH" XDG_RUNTIME_DIR="$hl" SWAYSOCK="$hl/sway.sock" WLR_BACKENDS=headless WLR_RENDERER=vulkan \
    WLR_RENDER_DRM_DEVICE="$headless_render" WLR_LIBINPUT_NO_DEVICES=1 "$sway_bin" -c "$hl/config" >"$hl/sway.log" 2>&1 &
  headless_pid=$! headless_dir=$hl
  trap headless_stop EXIT
  for _ in $(seq 50); do [ -S "$hl/wayland-1" ] && break; sleep 0.1; done
  [ -S "$hl/wayland-1" ] || { echo "headless sway did not start ($(tail -3 "$hl/sway.log"))" >&2; return 1; }
  headless_env=(XDG_RUNTIME_DIR="$hl" WAYLAND_DISPLAY=wayland-1)
  headless_msg=("$(dirname "$sway_bin")/swaymsg" -s "$hl/sway.sock")
}
kwin_start() {
  local kwin bus hl i=0 hz name at
  kwin=$(tool kwin_wayland kdePackages.kwin) doctor=$(tool kscreen-doctor kdePackages.libkscreen) bus=$(tool dbus-run-session dbus)
  [ -x "$kwin" ] && [ -x "$doctor" ] && [ -x "$bus" ] || { echo "no KWin for this (install kwin_wayland, kscreen-doctor and dbus-run-session, or nix)" >&2; return 1; }
  ls /dev/dri/renderD* >/dev/null 2>&1 || { echo "no GPU render node: how fast it is here would say nothing" >&2; return 1; }
  hl=$(mktemp -d -p "${TMPDIR:-/dev/shm}"); mkdir -m 700 "$hl/run" "$hl/home"
  [ -z "${kwin_rules:-}" ] || { mkdir "$hl/home/.config"; echo "$kwin_rules" >"$hl/home/.config/kwinrulesrc"; }
  headless_dir=$hl; trap headless_stop EXIT
  # (With no shader cache yet KWin 6.8 crashes in Mesa's compiler; the next start finds what the first one left.)
  for _ in 1 2 3; do
    rm -f "$hl/run/wayland-1"
    setsid env -i HOME="$hl/home" PATH="$(dirname "$bus"):$PATH" XDG_RUNTIME_DIR="$hl/run" XDG_DATA_DIRS="${XDG_DATA_DIRS:-}" "$bus" -- \
      sh -c 'echo "$DBUS_SESSION_BUS_ADDRESS" >"$XDG_RUNTIME_DIR/bus-address"; exec "$@"' - \
      "$kwin" --virtual --width "${1%x*}" --height "${1#*x}" --output-count "$(tr ',' '\n' <<<"$2" | wc -l)" --socket wayland-1 >"$hl/kwin.log" 2>&1 &
    headless_pid=$!
    headless_env=(XDG_RUNTIME_DIR="$hl/run" WAYLAND_DISPLAY=wayland-1 DBUS_SESSION_BUS_ADDRESS= XDG_CURRENT_DESKTOP=KDE XDG_SESSION_TYPE=wayland)
    for _ in $(seq 30); do kwin_screens >"$hl/screens" && break; kill -0 $headless_pid 2>/dev/null || break; sleep 0.1; done
    sleep 0.5; kill -0 $headless_pid 2>/dev/null && [ -s "$hl/screens" ] && break
  done
  [ -s "$hl/screens" ] || { echo "KWin did not start ($(tail -3 "$hl/kwin.log"))" >&2; return 1; }
  while read -r at name _; do # (from left to right)
    i=$((i + 1)) hz=$(cut -d, -f$i <<<"$2")
    env "${headless_env[@]}" QT_QPA_PLATFORM=wayland timeout 5 "$doctor" "output.$name.addCustomMode.${1%x*}.${1#*x}.$((hz * 1000)).full" >/dev/null 2>&1
    env "${headless_env[@]}" QT_QPA_PLATFORM=wayland timeout 5 "$doctor" "output.$name.mode.$1@$hz" >/dev/null 2>&1
  done <"$hl/screens"
  kwin_screens
}
# Its screens from left to right: "x name mode".
kwin_screens() {
  headless_env[2]="DBUS_SESSION_BUS_ADDRESS=$(cat "$headless_dir/run/bus-address" 2>/dev/null)"
  env "${headless_env[@]}" QT_QPA_PLATFORM=wayland timeout 5 "$doctor" -o 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' |
    awk '/^Output/ { name = $3 } /Modes:/ { mode = ""; for (i = 1; i <= NF; i++) if ($i ~ /\*/) mode = $i } /Geometry:/ { split($2, at, ","); print at[1], name, mode }' | sort -n | grep .
}
