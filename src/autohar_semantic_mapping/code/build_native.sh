#!/usr/bin/env bash
set -euo pipefail
root_dir="/home/router/Data/semantic_mapping_posefix_20261027T120555Z"
g++ -O3 -std=c++17 -fPIC -shared "$root_dir/code/map_native.cpp" -o "$root_dir/code/libmap_native.so"
g++ -O3 -std=c++17 -fPIC -shared -I/usr/include/eigen3 "$root_dir/code/navigation_native.cpp" -o "$root_dir/code/libnavigation_native.so"
