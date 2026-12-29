cmake_minimum_required(VERSION 3.18)
project(whatthefft VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(WTFFT_AVX2 "Enable runtime-dispatched x86-64 AVX2/FMA kernels" ON)
option(WTFFT_SIMD128 "Use 128-bit SIMD where supported by the compilation target" ON)
option(WTFFT_PYTHON "Build the Python extension" OFF)
option(WTFFT_TESTS "Build native tests" OFF)
option(WTFFT_TUNE_NATIVE "Tune instruction scheduling for the build CPU" OFF)

add_library(whatthefft src/api.cpp)
add_library(whatthefft::whatthefft ALIAS whatthefft)
target_compile_features(whatthefft PRIVATE cxx_std_17)
target_include_directories(whatthefft PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_definitions(whatthefft PRIVATE WTFFT_BUILD)
if(NOT WTFFT_SIMD128)
  target_compile_definitions(whatthefft PRIVATE WTFFT_NO_SIMD128)
endif()
if(BUILD_SHARED_LIBS)
  target_compile_definitions(whatthefft PUBLIC WTFFT_SHARED)
endif()
set_target_properties(whatthefft PROPERTIES POSITION_INDEPENDENT_CODE YES
    VERSION ${PROJECT_VERSION} SOVERSION 0
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  target_compile_options(whatthefft PRIVATE -Wall -Wextra -ffp-contract=off)
  if(WTFFT_TUNE_NATIVE)
    target_compile_options(whatthefft PRIVATE -mtune=native)
  endif()
  if(WTFFT_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
      AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm")
    set(avx2_sources src/avx2/double.cpp src/avx2/float.cpp src/avx2/interleaved.cpp
        src/avx2/split.cpp src/avx2/group.cpp src/avx2/sixteen.cpp src/avx2/axis.cpp
        src/avx2/decimation.cpp src/avx2/blocks.cpp src/avx2/compact.cpp)
    target_sources(whatthefft PRIVATE ${avx2_sources})
    target_compile_definitions(whatthefft PRIVATE WTFFT_HAVE_AVX2)
    set_source_files_properties(${avx2_sources} PROPERTIES COMPILE_OPTIONS
        "-mavx2;-mfma;-funroll-loops")
  endif()
endif()

if(WTFFT_PYTHON OR SKBUILD)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  Python_add_library(_core MODULE WITH_SOABI src/python.cpp)
  target_link_libraries(_core PRIVATE whatthefft)
  target_compile_features(_core PRIVATE cxx_std_17)
  install(TARGETS _core LIBRARY DESTINATION whatthefft)
endif()

if(NOT SKBUILD)
  install(TARGETS whatthefft EXPORT whatthefft-targets
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  set(config_dir ${CMAKE_INSTALL_LIBDIR}/cmake/whatthefft)
  install(EXPORT whatthefft-targets FILE whatthefft-config.cmake
      NAMESPACE whatthefft:: DESTINATION ${config_dir})
  write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/whatthefft-config-version.cmake"
      VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/whatthefft-config-version.cmake"
      DESTINATION ${config_dir})
  if(UNIX)
    file(RELATIVE_PATH WTFFT_PC_TO_PREFIX
        "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig" "${CMAKE_INSTALL_PREFIX}")
    set(WTFFT_PC_LIBS "")
    foreach(lib IN ITEMS stdc++ c++ m)
      if("${lib}" IN_LIST CMAKE_CXX_IMPLICIT_LINK_LIBRARIES)
        string(APPEND WTFFT_PC_LIBS " -l${lib}")
      endif()
    endforeach()
    configure_file(cmake/whatthefft.pc.in whatthefft.pc @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/whatthefft.pc"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
  endif()
  install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/whatthefft)
endif()

if(WTFFT_TESTS)
  enable_language(C)
  enable_testing()
  add_subdirectory(tests)
endif()
