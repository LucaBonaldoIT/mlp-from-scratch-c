#!/bin/sh
# Download the MNIST handwritten digits into data/ and unpack them.
# Files: 60000 training and 10000 test images, 28x28 grayscale, in IDX format.
set -eu

BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"
DIR="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$DIR"
cd "$DIR"

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then md5sum "$1" | cut -d' ' -f1
    else md5 -q "$1"; fi
}

while read -r name sum; do
    if [ -f "$name" ]; then
        echo "have $name"
        continue
    fi
    echo "downloading $name.gz"
    curl -fsSL "$BASE_URL/$name.gz" -o "$name.gz"
    if [ "$(md5_of "$name.gz")" != "$sum" ]; then
        echo "checksum mismatch for $name.gz" >&2
        rm -f "$name.gz"
        exit 1
    fi
    gunzip -f "$name.gz"
done <<'LIST'
train-images-idx3-ubyte f68b3c2dcbeaaa9fbdd348bbdeb94873
train-labels-idx1-ubyte d53e105ee54ea40749a09fcbcd1e9432
t10k-images-idx3-ubyte 9fb629c4189551a2d022fa330f9573f3
t10k-labels-idx1-ubyte ec29112dd5afa0611ce80d1b7f02629c
LIST

echo "MNIST ready in $DIR"
