cmake_minimum_required(VERSION 3.16)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    Debug Release RelWithDebInfo MinSizeRel)
endif()

project(fastColormaps LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(lut_baseline src/main.cpp)
target_include_directories(lut_baseline PRIVATE include)
target_compile_features(lut_baseline PRIVATE cxx_std_17)

# The comparison is a benchmark, so this target is always optimised and the
# compiler may autovectorise for the host ISA. Fast-math is not enabled:
# -O3/-march=native and /O2 /arch:AVX2 keep the integer palette results exact.
if(MSVC)
  target_compile_options(lut_baseline PRIVATE /O2)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|X86|x86_64|i[3-6]86")
    target_compile_options(lut_baseline PRIVATE /arch:AVX2)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(lut_baseline PRIVATE -O3 -march=native)
endif()
