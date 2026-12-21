#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH="$PWD/.deps/embree/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export IGN_GAZEBO_SYSTEM_PLUGIN_PATH="$PWD/.deps/gzbuild"
export IGN_PARTITION="${IGN_PARTITION:-ego_charuco_lab}" IGN_IP=127.0.0.1
exec ign gazebo -r "$@" "$PWD/gazebo/ego_charuco.sdf"
