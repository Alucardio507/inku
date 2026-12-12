{
  description = "inku - barebones pressure-sensitive drawing canvas";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux"; # change to aarch64-linux if needed
      pkgs = nixpkgs.legacyPackages.${system};
    in {
      devShells.${system}.default = pkgs.mkShell {
        nativeBuildInputs = with pkgs; [
          pkg-config
          wrapGAppsHook4
          rustc
          cargo
          clippy
          rustfmt
          # Much faster linker than GNU ld; wired in below, only inside this shell.
          mold
        ];
        buildInputs = with pkgs; [
          gtk4
          glib
          cairo
          pango
          gdk-pixbuf
          graphene
          libjxl
          adwaita-icon-theme
          # WGPU compute backends used by the GPU brush engine (Vulkan first, GLES fallback).
          vulkan-loader
          libglvnd
        ];
        # Link with mold (gcc's -fuse-ld): ~1.5 s off every rebuild, same binary. build.rustflags
        # is the lowest-priority flag source, so an explicit RUSTFLAGS still wins.
        CARGO_BUILD_RUSTFLAGS = "-C link-arg=-fuse-ld=mold";
        shellHook = ''
          export XDG_DATA_DIRS="$GSETTINGS_SCHEMAS_PATH:$XDG_DATA_DIRS"
          [ -d .git ] && [ ! -e .git/hooks/pre-commit ] && ln -s ../../scripts/agents-map.sh .git/hooks/pre-commit || true
        '';
      };
    };
}
