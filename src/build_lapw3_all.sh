#!/bin/sh
# build_lapw3_all.sh — build lapw3_all: WIEN2k's lapw3 changed so that it lists EVERY reflection,
# not only one per symmetry class (the change: lapw3_all.patch, in the output loop of fourir.frc).
#
# $WIENROOT is only read: its SRC_lapw3 is copied to build/lapw3_all of this repository and
# changed and compiled there.  Result: build/lapw3_all/lapw3 (the REAL version).
#
# Usage:  sh src/build_lapw3_all.sh
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
DIR=$REPO/build/lapw3_all

rm -rf "$DIR"
mkdir -p "$REPO/build"
cp -r "$WIENROOT/SRC_lapw3" "$DIR"
cd "$DIR"
patch -p1 < "$REPO/src/lapw3_all.patch"
make clean
make real
echo "built: $DIR/lapw3"
