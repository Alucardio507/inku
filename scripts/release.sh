#!/usr/bin/env bash
# Cut a release with one command: bump the version, commit, tag and push. GitHub then builds it,
# publishes it and points release.json at it (.github/workflows/release.yml).
#   scripts/release.sh            0.3.5 -> 0.3.6
#   scripts/release.sh minor      0.3.5 -> 0.4.0
#   scripts/release.sh major      0.3.5 -> 1.0.0
#   scripts/release.sh 0.4.2      that exact version
set -euo pipefail
cd "$(dirname "$0")/.."

[ "$(git branch --show-current)" = main ] || { echo "release from main" >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit or stash your changes first" >&2; exit 1; }
git pull --ff-only -q # picks up the last release's release.json commit

old=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -1)
IFS=. read -r major minor patch <<<"$old"
case "${1:-patch}" in
  patch) new="$major.$minor.$((patch + 1))" ;;
  minor) new="$major.$((minor + 1)).0" ;;
  major) new="$((major + 1)).0.0" ;;
  [0-9]*.[0-9]*.[0-9]*) new=$1 ;;
  *) sed -n '4,7s/^# \{0,1\}//p' "$0" >&2; exit 1 ;;
esac
git rev-parse -q --verify "refs/tags/v$new" >/dev/null && { echo "v$new already exists" >&2; exit 1; }

sed -i "0,/^version = \".*\"$/s//version = \"$new\"/" Cargo.toml
# (Every crate of the workspace: they share the version.)
sed -i '/^name = "inku\(-[a-z]*\)\?"$/{n;s/^version = .*/version = "'"$new"'"/}' Cargo.lock
git commit -qm "Release v$new" Cargo.toml Cargo.lock
git tag "v$new"
git push -q --atomic origin main "v$new"
echo "v$old -> v$new pushed. GitHub is building it: https://github.com/Alucardio507/ink/actions"
