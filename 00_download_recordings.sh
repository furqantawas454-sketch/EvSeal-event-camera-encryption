#!/bin/sh
# Downloads the recordings into data/ (3.2 GB to download, about 16 GB unpacked). Needs curl, tar and zstd.
set -e
cd "$(dirname "$0")"
mkdir -p data
cd data
for s in Test Train; do
  [ -d ibmGesture$s ] && continue
  curl -L -C - -o $s.tar.gz "https://zenodo.org/records/8060604/files/ibmGesture$s.tar.gz?download=1"
  tar xzf $s.tar.gz
  rm $s.tar.gz
done
if [ ! -e drone_events.raw ]; then
  curl -L -o drone.tar.zst "https://zenodo.org/records/10281437/files/2022_12_12_144923.tar.zst?download=1"
  tar --zstd -xf drone.tar.zst
  mv "$(find . -name '2022_12_12_144923_events.raw')" drone_events.raw
  rm drone.tar.zst
fi
