#!/bin/bash

SRC_DIR="/n/data1/hms/dbmi/zitnik/lab/users/jop1090/graph-reasoning-agents-refactor/benchmarks/stark/data/experiments/amazon/graph_explorer_gpt-4.1"
DEST_DIR="jpolonuer@login.rc.fas.harvard.edu:/n/holylfs06/LABS/mzitnik_lab/Users/jpolonuer/graph-reasoning-agents-refactor/benchmarks/stark/data/experiments/amazon"

echo "Copying pretraining checkpoints from O2 to Kempner..."
echo "Source: $SRC_DIR"
echo "Destination: $DEST_DIR"

# # Ensure destination directory exists
# if [[ "$DEST_DIR" == *:* ]]; then
#   REMOTE_HOST="${DEST_DIR%%:*}"
#   REMOTE_PATH="${DEST_DIR#*:}"
#   echo "Ensuring remote directory exists..."
#   ssh "$REMOTE_HOST" "mkdir -p \"$REMOTE_PATH\""
# else
#   echo "Ensuring local directory exists..."
#   mkdir -p "$DEST_DIR"
# fi

# Synchronize from O2 to Kempner (follow symlinks)
rsync -avzL -e ssh "$SRC_DIR" "$DEST_DIR"

echo "Synchronization complete."