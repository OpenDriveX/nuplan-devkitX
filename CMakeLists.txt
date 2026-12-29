cmake_minimum_required(VERSION 3.22...3.31)
project(nuplan_devkitx LANGUAGES C CXX)

# Enforce C++20 everywhere (zero GNU dialect leakage for cross-compiler portability)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

option(NUPLAN_BUILD_NO_CPP "Skip building the optional C++20 nanobind extension" OFF)
if(DEFINED ENV{NUPLAN_BUILD_NO_CPP} AND "$ENV{NUPLAN_BUILD_NO_CPP}" STREQUAL "1")
    set(NUPLAN_BUILD_NO_CPP ON)
endif()

if(NUPLAN_BUILD_NO_CPP)
    message(STATUS "nuplan-devkitX: NUPLAN_BUILD_NO_CPP=1; skipping C++20 extension.")
    return()
endif()

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)

# Locate nanobind's CMake config automatically via the active Python interpreter
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE _nb_cmake_res
)
if(NOT _nb_cmake_res EQUAL 0)
    message(FATAL_ERROR "Failed to query `python -m nanobind --cmake_dir`.")
endif()
find_package(nanobind CONFIG REQUIRED)

set(NUPLAN_FAST_CPP_SOURCES
    csrc/algo_exact_corridor.cpp
    csrc/algo_exact_sim.cpp
    csrc/exact_corridor.cpp
    csrc/exact_lqr.cpp
    csrc/exact_ode.cpp
    csrc/geom_primitives.cpp
    csrc/geos_bridge.cpp
    csrc/idm_batch.cpp
    csrc/module.cpp
    csrc/native_db_loader.cpp
    csrc/native_eval_runner.cpp
    csrc/native_external_eval.cpp
    csrc/native_features.cpp
    csrc/native_map.cpp
    csrc/native_metrics_engine.cpp
    csrc/native_sim_engine.cpp
    csrc/omegaconf_fast_c.cpp
    csrc/sqlite_bridge.cpp
)

if(NOT MSVC)
    # IEEE-754 compliant high-throughput optimization flags (never -ffast-math).
    # Keep -ffp-contract=off so explicit std::fma() uses hardware FMA while DoubleDouble arithmetic
    # and ring-closure invariants cannot be broken by asymmetric implicit FMA contraction.
    # Build portable baseline x86-64 wheels by default so linux_x86_64 wheels never SIGILL on
    # non-AVX2 hosts; opt in to AVX2/FMA for local native builds via NUPLAN_NATIVE_AVX2=1.
    set(NUPLAN_OPT_FLAGS -O3 -ffp-contract=off)
    # Strip build-machine paths from __FILE__, macros, and debug sections for privacy & reproducibility
    set(NUPLAN_REPRO_FLAGS
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
        "-ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=build"
        "-fdebug-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
        "-fdebug-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=build"
        "-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
        "-fmacro-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=build"
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND DEFINED ENV{NUPLAN_NATIVE_AVX2} AND NOT "$ENV{NUPLAN_NATIVE_AVX2}" STREQUAL "0" AND NOT DEFINED ENV{CIBUILDWHEEL})
        list(APPEND NUPLAN_OPT_FLAGS -mavx2 -mfma)
    endif()
endif()

# Private bundled official SQLite 3.55.0 amalgamation with hidden symbol visibility
# (zero dlopen dependency on legacy system libsqlite3 and zero symbol conflict with Python sqlite3).
add_library(nuplan_sqlite3 STATIC csrc/third_party/sqlite/sqlite3.c)
set_target_properties(nuplan_sqlite3 PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(nuplan_sqlite3 PRIVATE
    SQLITE_THREADSAFE=1
    SQLITE_OMIT_LOAD_EXTENSION=1
    SQLITE_DEFAULT_MEMSTATUS=0
    SQLITE_DQS=0
    SQLITE_USE_URI=1
    SQLITE_MAX_MMAP_SIZE=268435456
    SQLITE_OMIT_DEPRECATED=1
    SQLITE_TEMP_STORE=3
)
if(MSVC)
    target_compile_options(nuplan_sqlite3 PRIVATE /O2 /w)
else()
    target_compile_definitions(nuplan_sqlite3 PRIVATE
        "SQLITE_API=__attribute__((visibility(\"hidden\")))"
    )
    target_compile_options(nuplan_sqlite3 PRIVATE ${NUPLAN_OPT_FLAGS} ${NUPLAN_REPRO_FLAGS} -g0 -w)
endif()

# Per-CPython-ABI nanobind module with NB_STATIC and whole-program LTO.
nanobind_add_module(
    _fast_sim_cpp
    NB_STATIC
    LTO
    ${NUPLAN_FAST_CPP_SOURCES}
)

target_compile_features(_fast_sim_cpp PRIVATE cxx_std_20)
target_include_directories(_fast_sim_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/third_party/sqlite"
)
target_link_libraries(_fast_sim_cpp PRIVATE nuplan_sqlite3)

if(MSVC)
    target_compile_options(_fast_sim_cpp PRIVATE
        /O2
        /fp:precise
        /W4
        /wd4100
        /wd4244
    )
else()
    target_compile_definitions(_fast_sim_cpp PRIVATE
        "SQLITE_API=__attribute__((visibility(\"hidden\")))"
    )
    target_compile_options(_fast_sim_cpp PRIVATE
        ${NUPLAN_OPT_FLAGS}
        ${NUPLAN_REPRO_FLAGS}
        -g0
        -Wall
        -Wextra
    )
    target_link_options(_fast_sim_cpp PRIVATE ${NUPLAN_OPT_FLAGS})
    if(UNIX AND NOT APPLE)
        target_link_options(_fast_sim_cpp PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-s")
        target_link_libraries(_fast_sim_cpp PRIVATE dl m pthread)
    elseif(APPLE)
        # CPython C-API symbols used directly by csrc/ and not listed in nanobind's darwin-ld-cpython.sym
        target_link_options(_fast_sim_cpp PRIVATE
            "-Wl,-U,_PyObject_CallOneArg"
            "-Wl,-U,_PyFunction_GetCode"
            "-Wl,-U,_PyFunction_GetModule"
            "-Wl,-U,_PyFunction_Type"
        )
    endif()
endif()

install(TARGETS _fast_sim_cpp LIBRARY DESTINATION nuplan/_fast)

if(NOT CMAKE_CROSSCOMPILING)
    nanobind_add_stub(
        _fast_sim_cpp_stub
        MODULE _fast_sim_cpp
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/_fast_sim_cpp.pyi"
        PYTHON_PATH "$<TARGET_FILE_DIR:_fast_sim_cpp>"
        DEPENDS _fast_sim_cpp
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_fast_sim_cpp.pyi" DESTINATION nuplan/_fast)
endif()
