#!/bin/bash
# Maintainer tool: pack the scene assets in data/ into the archives fetched by scripts/download_assets.sh
# and write data/assets.sha256.  Upload afterwards, e.g.
#   huggingface-cli upload <user>/EvRoot data/.release --repo-type dataset
set -euo pipefail
cd "$(dirname "$0")/../data"
mkdir -p .release
for part in pandaset nuscenes; do
  items=(checkpoints/$part trajectories/$part)
  [ -d subsets/$part ] && items+=(subsets/$part)
  tar --owner=0 --group=0 --numeric-owner --sort=name --exclude='.ipynb_checkpoints' -cf .release/evroot_assets_$part.tar "${items[@]}"
done
(cd .release && sha256sum evroot_assets_*.tar) > assets.sha256
cat assets.sha256; du -sh .release/*
