#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Conda, Mamba and venv put their active interpreter first on PATH.
python_bin="${PYTHON:-$(command -v python3)}"
printf 'Gazebo scene Python: %s\n' "$python_bin"
root="$PWD/.deps/embree"
lib="$root/usr/lib/x86_64-linux-gnu"
packages=()
[[ -e "$lib/libembree3.so.3" ]] || packages+=(libembree3-3)
[[ -e "$root/usr/include/embree3/rtcore.h" ]] || packages+=(libembree-dev)
[[ -e "$lib/libtbb.so.2" ]] || packages+=(libtbb2)
if (( ${#packages[@]} )); then
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    (cd "$tmp"; apt-get download "${packages[@]}")
    for pkg in "$tmp"/*.deb; do dpkg-deb -x "$pkg" "$root"; done
fi
cmake -S gazebo -B .deps/gzbuild -DCMAKE_BUILD_TYPE=Release
cmake --build .deps/gzbuild
"$python_bin" -B -m gazebo.scene "$@"
