#!/bin/bash
set -ex

export CMAKE_C_COMPILER=/usr/bin/clang
export CMAKE_CXX_COMPILER=/usr/bin/clang++
repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=DEBUG -DCMAKE_COMPILE_WARNING_AS_ERROR=ON"
if [[ "$(uname -s)" != "Darwin" ]]; then
  BASE_CMAKE_ARGS+=" -DMLX_BUILD_METAL=OFF"
fi

run_test() {
  local cmake_sanitizer_flags=""
  local sanitizer_name
  echo "  Running tests with: $*"

  for sanitizer_name in "$@"; do
    cmake_sanitizer_flags+=" -DUSE_${sanitizer_name}=ON"
    case "$sanitizer_name" in
      ASAN)
        export ASAN_OPTIONS="detect_leaks=0"
        ;;
      UBSAN)
        export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
        ;;
      TSAN)
        export TSAN_OPTIONS="suppressions=${repo_root}/cmake/tsan_suppressions.txt"
        ;;
    esac
  done

  rm -rf build
  mkdir -p build
  pushd build > /dev/null

  cmake .. ${BASE_CMAKE_ARGS} ${cmake_sanitizer_flags}
  make -j "$(getconf _NPROCESSORS_ONLN)"
  ./tests/tests

  popd > /dev/null
  for sanitizer_name in "$@"; do
    unset ${sanitizer_name}_OPTIONS
  done
}

sanitizer_args=()
for arg in "$@"; do
  sanitizer_arg=$(echo "$arg" | tr '[:lower:]' '[:upper:]')
  if [[ "$sanitizer_arg" == "ASAN" || "$sanitizer_arg" == "UBSAN" || "$sanitizer_arg" == "TSAN" ]]; then
    sanitizer_args+=("$sanitizer_arg")
  else
    echo "Error: Invalid sanitizer '$arg'. Please use one of: ASAN, UBSAN, TSAN."
    exit 1
  fi
done

if [[ ${#sanitizer_args[@]} -eq 0 ]]; then
  echo "Error: No sanitizer given. Please use one or more of: ASAN, UBSAN, TSAN."
  exit 1
fi

run_test "${sanitizer_args[@]}"
echo "  ${sanitizer_args[*]} test run completed successfully."
