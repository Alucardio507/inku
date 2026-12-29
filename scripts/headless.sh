# Sourced by bench.sh and dev.sh: a sway of our own (the headless backend, rendering on the GPU's render
# node, so the GPU canvas runs as on a screen) for windows that must not show on the user's screens.
#   headless_start HZ    starts it (it ends with the script); then run programs with
#                        env "${headless_env[@]}" program
# fast_cores: see there. headless_start sets headless_env, headless_render and headless_msg (swaymsg to it). Needs sway, or nix to fetch it.
# The CPUs as fast as the fastest (0,1,2..), for measuring on the same ones each time; nothing if all are.
fast_cores() {
  grep -H . /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq 2>/dev/null | sed -E 's|.*/cpu([0-9]+)/.*:|\1 |' | sort -n |
    awk '{ cpu[NR] = $1; hz[NR] = $2; if ($2 > most) most = $2 }
      END { for (i = 1; i <= NR; i++) if (hz[i] == most) { list = list (n++ ? "," : "") cpu[i] } if (n < NR) print list }'
}
headless_stop() { kill -- "-$headless_pid" 2>/dev/null; wait "$headless_pid" 2>/dev/null; rm -rf "${headless_dir:?}"; }
headless_start() {
  local sway_bin hl
  sway_bin=$(command -v sway || true)
  [ -n "$sway_bin" ] || sway_bin=$(nix build --no-link --print-out-paths nixpkgs#sway 2>/dev/null | tail -1)/bin/sway
  [ -x "$sway_bin" ] || { echo "no sway for headless runs (install it, or nix)" >&2; return 1; }
  headless_render=$(ls /dev/dri/renderD* 2>/dev/null | head -1)
  [ -n "$headless_render" ] || { echo "no GPU render node for headless runs" >&2; return 1; }
  hl=$(mktemp -d); chmod 700 "$hl"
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
