#!/usr/bin/env bash

set -euo pipefail

project_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
executable="$project_directory/bin/Release/npp_image_processor"

if [[ -f "$executable.exe" ]]; then
  executable="$executable.exe"
fi

if [[ ! -x "$executable" && ! -f "$executable" ]]; then
  echo "Executable not found: $executable" >&2
  echo "Build the project first with:" >&2
  echo "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release" >&2
  echo "  cmake --build build --config Release" >&2
  exit 1
fi

mkdir -p "$project_directory/data/results"
cd "$project_directory"
"$executable" "$@"
