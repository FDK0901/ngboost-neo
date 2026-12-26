cmake_minimum_required(VERSION 3.24)
project(ngboost_neo VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(NGB_BUILD_PYTHON "Build the Python extension module" ON)
option(NGB_BUILD_LIB "Build libngboost, the library for C, C++ and Rust" OFF)
option(NGB_BUILD_TESTS "Build the tests and examples of libngboost" OFF)
option(NGB_USE_CUDA "Build the CUDA backend" OFF)
option(NGB_USE_HIP "Build the ROCm/HIP backend" OFF)
option(NGB_USE_MLX "Build the MLX backend" OFF)

# Floating-point contract for our own sources: never let the compiler fuse a
# multiply and an add on its own. Fusion happens only through ngb::madd(), which
# reproduces what the reference wheels do on each platform (see ngb/config.h).
set(NGB_FP_FLAGS -ffp-contract=off -fno-fast-math)

set(NGB_CORE_SOURCES
  src/core/parallel.cc
  src/core/device.cc
  src/rng/mt19937.cc
  src/numerics/lapack.cc
  src/numerics/npmath.cc
  src/data/features.cc
  src/dist/registry.cc
  src/dist/categorical.cc
  src/dist/row_kernels.cc
  src/dist/mvn_exact.cc
  src/dist/monte_carlo.cc
  src/dist/start.cc
  src/boost/native_manifold.cc
  src/boost/tree_learner.cc
  src/boost/booster.cc
  src/boost/train.cc
  src/api/distribution.cc
  src/api/estimator.cc
  src/tree/exact/exact_builder.cc
  src/tree/exact/general_builder.cc
  src/tree/exact/exact_index.cc
  src/tree/hist/binning.cc
  src/tree/hist/hist_builder.cc
)

find_package(Threads REQUIRED)
add_library(ngbcore STATIC ${NGB_CORE_SOURCES})
target_link_libraries(ngbcore PUBLIC Threads::Threads)

# Vendored collective layer of XGBoost. The namespace is renamed so that it can
# share a process with the real library.
if(NOT WIN32)
  file(GLOB NGB_XGB_COLL CONFIGURE_DEPENDS third_party/xgboost_collective/src/collective/*.cc)
  add_library(ngbcollective OBJECT ${NGB_XGB_COLL} src/collective/communicator.cc)
  target_include_directories(ngbcollective PRIVATE third_party/xgboost_collective/include
                             third_party/xgboost_collective/src src include)
  target_compile_definitions(ngbcollective PRIVATE xgboost=ngb_xgboost)
  target_compile_options(ngbcollective PRIVATE -w -fvisibility=hidden)
  set_target_properties(ngbcollective PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Vendored upstream numerical code: SciPy's xsf and root finders, and NumPy's
# legacy random variates. Each has to be compiled the way the wheel it comes from
# was, because a multiply-add contracted into one operation rounds differently:
#  - SciPy: contracted within an expression on arm64 (macOS and Linux), not at all
#    on x86-64, whose wheels target the baseline instruction set, which has no FMA;
#  - NumPy: contracted in its macOS arm64 wheel only.
# (Found by comparing results with the wheels: tests/parity/test_special.py and
# test_monte_carlo.py, on macOS arm64, Linux x86-64 and Linux aarch64.)
add_library(ngbspecial OBJECT src/numerics/special.cc src/numerics/roots.cc)
add_library(ngbnumpyrandom OBJECT src/rng/legacy.cc)
set(NGB_SPECIAL_FP_CONTRACT "" CACHE STRING
    "Floating-point contraction of the code from SciPy (empty: as the SciPy wheels of this platform)")
set(NGB_SPECIAL_CONTRACT "${NGB_SPECIAL_FP_CONTRACT}")
set(NGB_ARM64 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
  set(NGB_ARM64 ON)
endif()
if(NOT NGB_SPECIAL_CONTRACT)
  if(NOT NGB_ARM64)
    set(NGB_SPECIAL_CONTRACT off)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    # GCC before 14 reads "on" as "off". "fast" also contracts across statements,
    # which changes the last bit of some special functions.
    set(NGB_SPECIAL_CONTRACT fast)
    message(WARNING
      "GCC ${CMAKE_CXX_COMPILER_VERSION} cannot contract multiply-adds within expressions only "
      "(-ffp-contract=on needs GCC 14 or Clang). On arm64 some special functions can then differ "
      "from SciPy's in the last bit (with GCC 13.3: log_ndtr, which LogNormal's log score uses). The "
      "Python package checks the functions its distributions use when it is first used, and "
      "lets Python score the affected ones in tree_method=\"exact\". libngboost cannot check.")
  else()
    set(NGB_SPECIAL_CONTRACT on)
  endif()
endif()
target_compile_options(ngbspecial PRIVATE -ffp-contract=${NGB_SPECIAL_CONTRACT} -fno-fast-math)
if(APPLE AND NGB_ARM64)
  target_compile_options(ngbnumpyrandom PRIVATE -ffp-contract=on -fno-fast-math)
else()
  target_compile_options(ngbnumpyrandom PRIVATE -ffp-contract=off -fno-fast-math)
endif()
foreach(t ngbspecial ngbnumpyrandom)
  target_include_directories(${t} PRIVATE include src third_party/xsf/include)
  target_compile_options(${t} PRIVATE -w)
endforeach()
target_sources(ngbcore PRIVATE $<TARGET_OBJECTS:ngbspecial> $<TARGET_OBJECTS:ngbnumpyrandom>)
if(NOT WIN32)
  target_sources(ngbcore PRIVATE $<TARGET_OBJECTS:ngbcollective>)
else()
  target_sources(ngbcore PRIVATE src/collective/communicator.cc)
endif()
target_include_directories(ngbcore PUBLIC include src)
target_compile_options(ngbcore PRIVATE ${NGB_FP_FLAGS} -Wall -Wextra)
if(APPLE)
  # Same LAPACK NumPy's macOS wheels call (ILP64 symbols of the new interface).
  target_link_libraries(ngbcore PUBLIC "-framework Accelerate")
else()
  target_link_libraries(ngbcore PUBLIC ${CMAKE_DL_LIBS})
endif()

if(NGB_BUILD_PYTHON OR NGB_USE_MLX)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
endif()

# ---- GPU backends -------------------------------------------------------------
# CUDA and ROCm/HIP share one source (src/backend/gpu); a build has at most one.
if(NGB_USE_CUDA AND NGB_USE_HIP)
  message(FATAL_ERROR "NGB_USE_CUDA and NGB_USE_HIP cannot both be ON in one build")
endif()

if(NGB_USE_CUDA)
  # Compile for the GPU of the build machine unless told otherwise; pass
  # -DCMAKE_CUDA_ARCHITECTURES=all-major for a build to be used elsewhere.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  add_library(ngbgpu OBJECT src/backend/gpu/gpu_hist.cu)
  target_include_directories(ngbgpu PRIVATE include src)
  target_compile_definitions(ngbgpu PRIVATE NGB_USE_CUDA)
  set_target_properties(ngbgpu PROPERTIES CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
  # No fused multiply-adds on the device either: the device follows the host's arithmetic.
  target_compile_options(ngbgpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  target_sources(ngbcore PRIVATE $<TARGET_OBJECTS:ngbgpu>)
  target_compile_definitions(ngbcore PUBLIC NGB_USE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(ngbcore PUBLIC CUDA::cudart)
endif()

if(NGB_USE_HIP)
  # hipcc drives the device compiler; calling it directly avoids depending on
  # CMake's HIP language support being set up on the machine.
  if(NOT ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
      set(ROCM_PATH $ENV{ROCM_PATH})
    else()
      set(ROCM_PATH /opt/rocm)
    endif()
  endif()
  find_program(NGB_HIPCC hipcc HINTS ${ROCM_PATH}/bin REQUIRED)
  set(NGB_HIP_OBJECT ${CMAKE_CURRENT_BINARY_DIR}/gpu_hist_hip.o)
  # The object is rebuilt when any header of the project changes: the row
  # formulas of src/dist/rows.h are compiled into it, with all they include.
  file(GLOB_RECURSE NGB_HIP_HEADERS CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.h ${CMAKE_SOURCE_DIR}/include/*.h)
  add_custom_command(
    OUTPUT ${NGB_HIP_OBJECT}
    COMMAND ${NGB_HIPCC} -c -O2 -fPIC -std=c++17 -ffp-contract=off -DNGB_USE_HIP
            -I${CMAKE_SOURCE_DIR}/include -I${CMAKE_SOURCE_DIR}/src
            -x hip ${CMAKE_SOURCE_DIR}/src/backend/gpu/gpu_hist.cu -o ${NGB_HIP_OBJECT}
    DEPENDS src/backend/gpu/gpu_hist.cu ${NGB_HIP_HEADERS}
    COMMENT "Compiling the ROCm/HIP histogram device with hipcc")
  set_source_files_properties(${NGB_HIP_OBJECT} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  target_sources(ngbcore PRIVATE ${NGB_HIP_OBJECT})
  target_compile_definitions(ngbcore PUBLIC NGB_USE_HIP)
  find_library(NGB_AMDHIP64 amdhip64 HINTS ${ROCM_PATH}/lib REQUIRED)
  target_link_libraries(ngbcore PUBLIC ${NGB_AMDHIP64})
endif()

if(NGB_USE_MLX)
  # MLX ships its C++ library, headers and CMake package inside its Python
  # wheel; MLX_ROOT is that package directory (.../site-packages/mlx).
  if(NOT MLX_ROOT)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c "import mlx.core, os; print(os.path.dirname(mlx.core.__file__))"
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE MLX_ROOT ERROR_QUIET)
  endif()
  if(NOT MLX_ROOT OR NOT EXISTS "${MLX_ROOT}/share/cmake/MLX/MLXConfig.cmake")
    message(FATAL_ERROR
      "NGB_USE_MLX needs the mlx Python package (it carries MLX's C++ library and headers). "
      "Install it and pass its directory, for example:\n"
      "  pip install mlx\n"
      "  pip install . -C cmake.define.NGB_USE_MLX=ON "
      "-C cmake.define.MLX_ROOT=$(python -c \"import mlx.core, os; print(os.path.dirname(mlx.core.__file__))\")")
  endif()
  find_package(MLX CONFIG REQUIRED PATHS "${MLX_ROOT}/share/cmake/MLX" NO_DEFAULT_PATH)
  set(NGB_METAL_ROWS ${CMAKE_CURRENT_BINARY_DIR}/gen/metal_rows.h)
  add_custom_command(OUTPUT ${NGB_METAL_ROWS}
    COMMAND "${Python_EXECUTABLE}" ${CMAKE_CURRENT_SOURCE_DIR}/tools/gen_metal.py ${CMAKE_CURRENT_SOURCE_DIR} ${NGB_METAL_ROWS}
    DEPENDS tools/gen_metal.py src/dist/rows.h src/backend/gpu/dev_math.h src/backend/mlx/dd.metal
            src/backend/mlx/dd_special.metal)
  add_library(ngbmlx OBJECT src/backend/mlx/mlx_hist.cc ${NGB_METAL_ROWS})
  target_include_directories(ngbmlx PRIVATE include src ${CMAKE_CURRENT_BINARY_DIR}/gen)
  target_compile_definitions(ngbmlx PRIVATE NGB_USE_MLX)
  target_compile_features(ngbmlx PRIVATE cxx_std_20)
  target_compile_options(ngbmlx PRIVATE -w)
  target_link_libraries(ngbmlx PRIVATE mlx)
  target_sources(ngbcore PRIVATE $<TARGET_OBJECTS:ngbmlx>)
  target_compile_definitions(ngbcore PUBLIC NGB_USE_MLX)
  target_link_libraries(ngbcore PUBLIC mlx)
  set(NGB_MLX_RPATH "${MLX_ROOT}/lib")
endif()

# ---- libngboost: the core without Python (include/ngboost.h) ---------------------
if(NGB_BUILD_LIB OR NGB_BUILD_TESTS)
  include(GNUInstallDirs)
  set(NGB_API_SOURCES src/api/c_api.cc)
  set(NGB_LIB_VERSION "${PROJECT_VERSION}")
  # shared: only the ngb_* functions are visible
  add_library(ngboost SHARED ${NGB_API_SOURCES})
  target_link_libraries(ngboost PRIVATE ngbcore)
  set_target_properties(ngboost PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR}
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  if(APPLE)
    target_link_options(ngboost PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/src/api/exports.txt")
  else()
    target_link_options(ngboost PRIVATE "LINKER:--exclude-libs,ALL")
  endif()
  # static: one archive with everything in it, for a single self-contained program
  add_library(ngboost_static STATIC ${NGB_API_SOURCES} ${NGB_CORE_SOURCES} $<TARGET_OBJECTS:ngbspecial>
    $<TARGET_OBJECTS:ngbnumpyrandom>
    $<TARGET_OBJECTS:ngbcollective>)
  target_compile_definitions(ngboost_static PUBLIC NGB_STATIC)
  target_link_libraries(ngboost_static PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  if(APPLE)
    target_link_libraries(ngboost_static PUBLIC "-framework Accelerate")
  endif()
  # the command-line program: train, predict, and the tracker of a distributed fit
  add_executable(ngboost_cli src/api/cli.cc)
  set_target_properties(ngboost_cli PROPERTIES OUTPUT_NAME ngboost)
  if(NGB_USE_CUDA OR NGB_USE_HIP OR NGB_USE_MLX)
    target_link_libraries(ngboost_cli PRIVATE ngboost)
  else()
    target_link_libraries(ngboost_cli PRIVATE ngboost_static)
  endif()
  target_compile_options(ngboost_cli PRIVATE -Wall -Wextra)
  foreach(t ngboost ngboost_static)
    target_include_directories(${t} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}> PRIVATE src)
    target_compile_definitions(${t} PRIVATE NGB_VERSION="${NGB_LIB_VERSION}")
    target_compile_options(${t} PRIVATE ${NGB_FP_FLAGS} -Wall -Wextra)
  endforeach()
  install(TARGETS ngboost ngboost_static ngboost_cli EXPORT ngboostTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES include/ngboost.h include/ngboost.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT ngboostTargets NAMESPACE ngboost:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ngboost
    FILE ngboostTargets.cmake)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/ngboostConfig.cmake
    "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\ninclude(\${CMAKE_CURRENT_LIST_DIR}/ngboostTargets.cmake)\n")
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/ngboostConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ngboost)
endif()

if(NGB_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/capi)
endif()

if(NGB_BUILD_PYTHON)
  if(NOT nanobind_DIR)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  endif()
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC src/python/module.cc)
  target_link_libraries(_core PRIVATE ngbcore)
  if(NGB_USE_MLX)
    # find libmlx.dylib next to the installed mlx package: by absolute path for
    # a developer build, and relative to this module (site-packages/ngboost_neo)
    # for an installed one
    set_target_properties(_core PROPERTIES
      BUILD_RPATH "${NGB_MLX_RPATH}"
      INSTALL_RPATH "@loader_path/../mlx/lib")
  endif()
  target_compile_options(_core PRIVATE ${NGB_FP_FLAGS})
  if(NOT SKBUILD)
    # Developer build: drop the module next to the Python sources.
    set_target_properties(_core PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/ngboost_neo")
  else()
    install(TARGETS _core LIBRARY DESTINATION ngboost_neo)
  endif()
endif()
