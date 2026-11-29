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
        shellHook = ''
          export XDG_DATA_DIRS="$GSETTINGS_SCHEMAS_PATH:$XDG_DATA_DIRS"
        '';
      };
    };
}
