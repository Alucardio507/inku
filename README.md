# inku

A pressure-sensitive drawing canvas (GTK4 + wgpu) that saves JPEG XL files. Linux, x86-64.

## Install (Nix flake)

The flake installs the binary GitHub built for the latest release. Nothing is compiled on your machine.

Try it without installing:

```sh
nix run github:Alucardio507/ink
```

### NixOS

In your `/etc/nixos/flake.nix`, add the input and the package:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    inku.url = "github:Alucardio507/ink";
  };

  outputs = { nixpkgs, inku, ... }: {
    nixosConfigurations.your-hostname = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        { environment.systemPackages = [ inku.packages.x86_64-linux.default ]; }
      ];
    };
  };
}
```

Then run `sudo nixos-rebuild switch`. inku and its references window (`inku-refs`: a folder of pictures to draw from, beside the canvas) show up in your app launcher.

For Home Manager, put the same package in `home.packages` instead.

Do not add `inku.inputs.nixpkgs.follows = "nixpkgs"`. The release binary is linked against the libraries in inku's own `flake.lock`, so it has to keep them.

### Updating

```sh
nix flake update inku          # in /etc/nixos
sudo nixos-rebuild switch
```

### Without NixOS

```sh
nix profile install github:Alucardio507/ink
nix profile upgrade --all      # later, to update
```

## Packages

| Package | What it is |
| --- | --- |
| `default` | The latest release, downloaded (from source if there is no release yet) |
| `source` | The same app compiled on your machine |
| `unwrapped` | The bare binaries. This is what the release workflow builds |

## Releasing

From a clean `main`:

```sh
scripts/release.sh          # 0.3.5 -> 0.3.6
scripts/release.sh minor    # 0.3.5 -> 0.4.0
scripts/release.sh 1.0.0    # an exact version
```

The script bumps the version in `Cargo.toml`, commits, tags `vX.Y.Z` and pushes. The tag starts `.github/workflows/release.yml`, which:

1. builds `.#unwrapped` (the release profile),
2. publishes a GitHub release with `inku-x86_64-linux.tar.gz`, and
3. commits the new version and hash to `release.json` on `main`, so the flake installs that release.

After you update `flake.lock`, cut a release. The prebuilt binary is linked against the locked libraries.

## Development

```sh
nix develop
cargo run               # optimised dev build
scripts/dev.sh check    # lints and the tests of what changed (--deep: every test): prints only what is wrong
scripts/dev.sh          # what else it does
```
