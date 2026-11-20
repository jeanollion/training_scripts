#!/bin/bash
# Builds a development PixMClass image (tag pixmclass:hitldev-<tf version>) from local worktrees of dataset_iterator, pix_mclass and training_scripts (hitl branches).
# usage: build_hitl_dev.sh [tf version (default 2.18.0)]
set -e
TF=${1:-2.18.0}
DEV=${DEV_DIR:-$HOME/Dev}
CTX=$(mktemp -d)
trap "rm -rf $CTX" EXIT
cp -r $DEV/dataset_iterator-hitl $CTX/dataset_iterator
cp -r $DEV/pix_mclass-hitl $CTX/pix_mclass
cp -r $DEV/training_scripts-hitl/training_scripts $CTX/training_scripts
rm -rf $CTX/*/.git
KERAS=""
if [ "$TF" != "2.14.0" ] && [ "$TF" != "2.7.1" ]; then KERAS="tf-keras==$TF"; fi
docker build -t pixmclass:hitldev-$TF --build-arg BASE=jeanollion/training_dnn:tf-$TF --build-arg KERAS_PKG="$KERAS" -f $(dirname $(readlink -f $0))/pixmclass_hitl_dev.dockerfile $CTX
