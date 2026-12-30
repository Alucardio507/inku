{
  description = "inku - barebones pressure-sensitive drawing canvas";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      lib = pkgs.lib;

      # The GitHub release the default package installs. Written by .github/workflows/release.yml
      # after it publishes a release; an empty hash (no release yet) means build from source.
      release = lib.importJSON ./release.json;

      # Libraries the binary links against.
      libs = with pkgs; [ gtk4 glib cairo pango gdk-pixbuf graphene libjxl libheif ];

      # The bare binary compiled from this checkout ([profile.release] in Cargo.toml).
      # The release workflow builds exactly this and attaches it to the GitHub release.
      unwrapped = pkgs.rustPlatform.buildRustPackage {
        pname = "inku-unwrapped";
        version = (lib.importTOML ./Cargo.toml).workspace.package.version;
        # Only what the build reads, so a release.json commit does not change the source.
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [ ./Cargo.toml ./Cargo.lock ./crates ];
        };
        cargoLock.lockFile = ./Cargo.lock;
        nativeBuildInputs = [ pkgs.pkg-config ];
        buildInputs = libs;
        doCheck = false; # tests need a GPU device
        env.RUSTFLAGS = "-C target-cpu=x86-64-v3";
      };

      # The binaries (in the folder `bin` of `src`) made into the app: their libraries found, the GTK wrapper,
      # Vulkan / GL for wgpu, and desktop entries so they show in the launcher.
      # `references`: the references window is among them (it is not in releases up to 0.3.14).
      app = { version, src, bin, references ? true }: pkgs.stdenv.mkDerivation {
        pname = "inku";
        inherit version src;
        nativeBuildInputs = with pkgs; [ autoPatchelfHook wrapGAppsHook4 copyDesktopItems ];
        buildInputs = libs ++ [ pkgs.adwaita-icon-theme pkgs.stdenv.cc.cc.lib ];
        installPhase = ''
          runHook preInstall
          install -Dm755 -t $out/bin ${bin}/inku ${lib.optionalString references "${bin}/inku-refs"}
          runHook postInstall
        '';
        # wgpu dlopens Vulkan / GL at runtime.
        preFixup = ''
          gappsWrapperArgs+=(--prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.vulkan-loader pkgs.libglvnd ]})
        '';
        desktopItems = [
          (pkgs.makeDesktopItem {
            name = "dev.barebones.inku";
            desktopName = "inku";
            genericName = "Drawing Canvas";
            comment = "Pressure-sensitive drawing canvas";
            exec = "inku";
            icon = "applications-graphics";
            startupWMClass = "dev.barebones.inku";
            categories = [ "Graphics" "2DGraphics" "RasterGraphics" ];
          })
        ] ++ lib.optional references (pkgs.makeDesktopItem {
          name = "dev.barebones.inku.references";
          desktopName = "inku references";
          genericName = "Drawing References";
          comment = "Pictures to draw from, beside inku";
          exec = "inku-refs";
          icon = "applications-graphics";
          startupWMClass = "dev.barebones.inku.references";
          categories = [ "Graphics" "2DGraphics" "Viewer" ];
        });
        meta = {
          description = "Pressure-sensitive drawing canvas";
          homepage = "https://github.com/Alucardio507/ink";
          mainProgram = "inku";
          platforms = [ system ];
        };
      };

      # The released binary, downloaded: nothing is compiled on the installing machine.
      prebuilt = app {
        inherit (release) version;
        src = pkgs.fetchurl {
          url = "https://github.com/Alucardio507/ink/releases/download/v${release.version}/inku-x86_64-linux.tar.gz";
          inherit (release) hash;
        };
        bin = ".";
        references = lib.versionOlder "0.3.14" release.version;
      };

      # The same app compiled from this checkout.
      source = app { inherit (unwrapped) version; src = unwrapped; bin = "bin"; };
    in {
      packages.${system} = {
        default = if release.hash == "" then source else prebuilt;
        inherit prebuilt source unwrapped;
      };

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
          libheif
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
          # wgpu opens the Vulkan / GL loaders at run time: the test binaries of the crates without
          # GTK (which would bring them along) find them here, as the app's wrapper does.
          export LD_LIBRARY_PATH="${lib.makeLibraryPath [ pkgs.vulkan-loader pkgs.libglvnd ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          # Temporary files (tests, the linker, mktemp) in memory: /tmp may be on the SSD.
          if mkdir -p -m 700 "/dev/shm/inku-$UID" 2>/dev/null && [ -O "/dev/shm/inku-$UID" ]; then
            export TMPDIR="/dev/shm/inku-$UID" TMP="/dev/shm/inku-$UID" TEMP="/dev/shm/inku-$UID" TEMPDIR="/dev/shm/inku-$UID"
          fi
          [ -d .git ] && [ ! -e .git/hooks/pre-commit ] && ln -s ../../scripts/agents-map.sh .git/hooks/pre-commit || true
        '';
      };
    };
}
