
# * * * * * * * * * * * * * * * * * * * * *
# * * Helper functions to detect LAPACK * *
# * * * * * * * * * * * * * * * * * * * * *

# try_get_lapacke_with_cmake
# ------------------------------
#
# This method will try to locate LAPACKE using CMake find_package() mechanism.
#
# This functions sets the following variables in the parent scope:
#
# * In case of success:
#
#   * LAPACKE_WITH_CMAKE_SUCCESS to ON
#   * LAPACKE_WITH_CMAKE_LIBS to targets to link against lapack
#
# * In case of failure:
#
#   * LAPACKE_WITH_CMAKE_SUCCESS to OFF
function(try_get_lapacke_with_cmake)

  message(CHECK_START "Trying with find_package()")
  find_package(LAPACKE)

  if(LAPACKE_FOUND)
    set(LAPACKE_WITH_CMAKE_SUCCESS ON PARENT_SCOPE)
    set(LAPACKE_WITH_CMAKE_LIBS lapacke PARENT_SCOPE)
    set(LAPACKE_WITH_CMAKE_INCLUDE_DIR ${LAPACKE_INCLUDE_DIR} PARENT_SCOPE)
    message(CHECK_PASS "success! Found LAPACKE ${LAPACKE_VERSION}")
    message(STATUS "INSIDE2: ${LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR} ${TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR}")

  else()
    set(LAPACKE_WITH_CMAKE_SUCCESS OFF PARENT_SCOPE)
    message(CHECK_FAIL "not found")
  endif()
endfunction()

# try_get_lapacke_with_pkgconfig
# ----------------------------------
#
# This method will try to locate LAPACKE using PkgConfig.
#
# This functions sets the following variables in the parent scope:
#
# * In case of success:
#
#   * LAPACKE_WITH_PKGCONFIG_SUCCESS to ON
#   * LAPACKE_WITH_PKGCONFIG_LIBS to targets to link against lapack
#
# * In case of failure:
#
#   * LAPACKE_WITH_PKGCONFIG_SUCCESS to OFF
#   * LAPACKE_WITH_PKGCONFIG_REASON to
#
#     * "MISSING_PKGCONFIG" if PKGCONFIG is not available
#     * "MISSING_LAPACKE" if lapacke.pc is not found
function(try_get_lapacke_with_pkgconfig)
  message(CHECK_START "Trying with PkgConfig")
  find_package(PkgConfig)
  if(NOT PkgConfig_FOUND)
    message(CHECK_FAIL "PkgConfig not available")
    set(LAPACKE_WITH_PKGCONFIG_SUCCESS OFF PARENT_SCOPE)
    set(LAPACKE_WITH_PKGCONFIG_REASON "MISSING_PKGCONFIG" PARENT_SCOPE)
    return()
  endif()

  pkg_check_modules(lapacke IMPORTED_TARGET lapacke lapack blas)
  if(NOT lapacke_FOUND)
    message(CHECK_FAIL "not found")
    set(LAPACKE_WITH_PKGCONFIG_SUCCESS OFF PARENT_SCOPE)
    set(LAPACKE_WITH_PKGCONFIG_REASON "MISSING_LAPACKE" PARENT_SCOPE)
    return()
  endif()

  # Validate the imported target before declaring success. A stale
  # lapacke.pc — e.g. one shipped into site-packages by a previous wheel
  # build that used the FETCH strategy — reports include dirs under a
  # deleted pip staging prefix (/tmp/tmpXXXX/wheel/platlib/include).
  # Reject it here so detection falls through to the CMAKE / FETCH
  # strategies instead of dying at CMake generate time.
  get_target_property(TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR
                      PkgConfig::lapacke INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR)
    set(TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR "")
  endif()
  foreach(tmp_lapacke_incdir IN LISTS TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR)
    if(NOT EXISTS "${tmp_lapacke_incdir}")
      message(CHECK_FAIL
              "found a lapacke.pc, but it reports the non-existent include \
directory '${tmp_lapacke_incdir}'. This is a stale .pc file (likely left in \
site-packages by a previous build that fetched LAPACK); delete it or the \
pkgconfig directory containing it.")
      set(LAPACKE_WITH_PKGCONFIG_SUCCESS OFF PARENT_SCOPE)
      set(LAPACKE_WITH_PKGCONFIG_REASON "STALE_LAPACKE_PC" PARENT_SCOPE)
      return()
    endif()
  endforeach()

  message(CHECK_PASS
          "success! Found LAPACKE ${lapacke_VERSION} in ${lapacke_LIBDIR}")
  set(LAPACKE_WITH_PKGCONFIG_SUCCESS ON PARENT_SCOPE)
  set(LAPACKE_WITH_PKGCONFIG_LIBS PkgConfig::lapacke PARENT_SCOPE)
  set(LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR ${TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR} PARENT_SCOPE)
endfunction()

# try_get_lapacke_with_cpm
# ----------------------------
#
# This method will use CPM (CMake Package Manager) to fetch LAPACK sources and
# add them to the build tree with enabled LAPACKE support.
#
# This function sets to following variables in the parent scope:
#
# * LAPACKE_WITH_CPM_SUCCESS to ON
# * LAPACKE_WITH_CPM_LIBS to the link targets
function(try_get_lapacke_with_cpm)
  include(CPM)
  message(CHECK_START "Trying with automatic fetching of Reference LAPACK")
  enable_language(Fortran)
  CPMAddPackage(
    NAME lapack
    GITHUB_REPOSITORY Reference-LAPACK/lapack
    GIT_TAG 6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca # v3.12.1
    OPTIONS "LAPACKE"
            "ON"
            "CMAKE_POSITION_INDEPENDENT_CODE"
            "ON"
            "CMAKE_UNITY_BUILD"
            "ON"
            "CMAKE_UNITY_BUILD_BATCH_SIZE"
            64)
  set(LAPACKE_WITH_CPM_SUCCESS ON PARENT_SCOPE)
  set(LAPACKE_WITH_CPM_LIBS lapacke lapack PARENT_SCOPE)
  get_target_property(TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIRS lapacke INTERFACE_INCLUDE_DIRECTORIES)
  set(LAPACKE_WITH_PKGCONFIG_INCLUDE_DIRS ${TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIRS} PARENT_SCOPE)
  message(CHECK_PASS "done")
  message(STATUS "INSIDE3: ${LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR} ${TMP_LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR}")
endfunction()

# get_lapacke
# ---------------
#
# This method will try to make LAPACKE available using the following strategies:
#
# * PKGCONFIG: use the function "try_get_lapacke_with_pkgconfig"
# * CMAKE: use the function "try_get_lapacke_with_cmake"
# * FETCH: use the function "try_get_lapacke_with_cpm"
#
# The following rules are applied to select the attempted strategies:
#
# * The PKGCONFIG strategy is only attempted if GBT_LAPACKE_DETECT_WITH is
#   "AUTO" or "PKGCONFIG"
# * The CMAKE strategy is only attempted if GBT_LAPACKE_DETECT_WITH is "AUTO" or
#   "CMAKE".
# * The FETCH strategy is only attempted if GBT_LAPACKE_FETCH is "AUTO" or "ON".
# * The CMAKE and PKGCONFIG strategies are forcefully disabled if
#   GBT_LAPACKE_FETCH is "ON"
#
# If no strategy is attempted, the function raises a warning and does not set
# any variable in parent scope. In this case, it is the user responsibility to
# set GBT_LAPACKE_LIBS to any relevant value.
#
# If at least one strategy is attempted and if no strategy succeeds, the method
# fails with a fatal error explaining how to help attempted strategies to work.
#
# If one strategy succeeds, the following variables are set in parent scope:
#
# * GBT_LAPACKE_LIBS: list of libraries to link against to use LAPACKE
# * GBT_LAPACKE_GET_SUCCESS: ON
# * GBT_LAPACKE_GET_STRATEGY: strategy that succeeded (PKGCONFIG|CMAKE|FETCH )
function(get_lapacke) 
  # cmake-lint: disable=R0912,R0915
  message(CHECK_START "Locating LAPACKE")

  # Normalize option values so lowercase/mixed-case (e.g. "on", "auto",
  # "pkgconfig") work the same as the canonical uppercase forms advertised in
  # the docs. All comparisons below are case-sensitive STREQUAL, so without
  # this a value like GBT_LAPACKE_FETCH=on would silently match neither "ON"
  # nor "AUTO" — disabling fetch AND failing to bypass pkgconfig.
  string(TOUPPER "${GBT_LAPACKE_DETECT_WITH}" GBT_LAPACKE_DETECT_WITH)
  string(TOUPPER "${GBT_LAPACKE_FETCH}" GBT_LAPACKE_FETCH)

  if (NOT ${GBT_LAPACKE_DETECT_WITH} AND NOT ${GBT_LAPACKE_FETCH})
    set(${GBT_LAPACKE_DETECT_WITH} "AUTO")
    set(${GBT_LAPACKE_FETCH} OFF)
  endif()

  # I. Detect enabled strategies
  if(GBT_LAPACKE_DETECT_WITH STREQUAL "AUTO" OR GBT_LAPACKE_DETECT_WITH
                                                STREQUAL "PKGCONFIG")
    set(pkgconfig_strategy_enabled ON)
  else()
    set(pkgconfig_strategy_enabled OFF)
  endif()
  if(GBT_LAPACKE_DETECT_WITH STREQUAL "AUTO" OR GBT_LAPACKE_DETECT_WITH
                                                STREQUAL "CMAKE")
    set(cmake_strategy_enabled ON)
  else()
    set(cmake_strategy_enabled OFF)
  endif()
  if(GBT_LAPACKE_FETCH STREQUAL "AUTO" OR GBT_LAPACKE_FETCH STREQUAL "ON")
    set(fetch_strategy_enabled ON)
  else()
    set(fetch_strategy_enabled OFF)
  endif()
  if(GBT_LAPACKE_FETCH STREQUAL "ON")
    set(pkgconfig_strategy_enabled OFF)
    set(cmake_strategy_enabled OFF)
  endif()

  if(pkgconfig_strategy_enabled OR cmake_strategy_enabled
     OR fetch_strategy_enabled)
    set(any_strategy_enabled ON)
  else()
    set(any_strategy_enabled OFF)
  endif()

  # II. Apply the PkgConfig strategy if enabled
  if(pkgconfig_strategy_enabled)
    try_get_lapacke_with_pkgconfig()
    if(LAPACKE_WITH_PKGCONFIG_SUCCESS)
      set(GBT_LAPACKE_LIBS "${LAPACKE_WITH_PKGCONFIG_LIBS}" PARENT_SCOPE)
      set(GBT_LAPACKE_INCLUDE_DIR "${LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR}" PARENT_SCOPE)
      set(GBT_LAPACKE_GET_SUCCESS ON PARENT_SCOPE)
      set(GBT_LAPACKE_GET_STRATEGY "PKGCONFIG" PARENT_SCOPE)
      message(STATUS "INSIDE4: ${LAPACKE_WITH_PKGCONFIG_INCLUDE_DIR}")

      message(CHECK_PASS "found with pkgconfig")
      return()
    endif()
  endif()

  # III. Apply the CMake strategy if enabled
  if(cmake_strategy_enabled)
    try_get_lapacke_with_cmake()
    if(LAPACKE_WITH_CMAKE_SUCCESS)
      set(GBT_LAPACKE_LIBS "${LAPACKE_WITH_CMAKE_LIBS}" PARENT_SCOPE)
      set(GBT_LAPACKE_INCLUDE_DIR "${LAPACKE_WITH_CMAKE_INCLUDE_DIR}" PARENT_SCOPE)
      set(GBT_LAPACKE_GET_SUCCESS ON PARENT_SCOPE)
      set(GBT_LAPACKE_GET_STRATEGY "CMAKE" PARENT_SCOPE)
      message(STATUS "INSIDE5: ${LAPACKE_WITH_CMAKE_INCLUDE_DIR}")
      message(CHECK_PASS "found with find_package()")
      return()
    endif()
  endif()

  # IV. Apply the Fetch strategy if enabled
  if(fetch_strategy_enabled)
    try_get_lapacke_with_cpm()
    if(LAPACKE_WITH_CPM_SUCCESS)
      set(GBT_LAPACKE_LIBS "${LAPACKE_WITH_CPM_LIBS}" PARENT_SCOPE)
      set(GBT_LAPACKE_INCLUDE_DIR "${LAPACKE_WITH_CPM_INCLUDE_DIR}" PARENT_SCOPE)
      set(GBT_LAPACKE_GET_SUCCESS ON PARENT_SCOPE)
      set(GBT_LAPACKE_GET_STRATEGY "FETCH" PARENT_SCOPE)
      message(STATUS "INSIDE6: ${LAPACKE_WITH_CPM_INCLUDE_DIR}")
      message(CHECK_PASS "added to build tree with automatic fetching")
      return()
    endif()
  endif()

  # V. Fail if any strategy was applied
  if(any_strategy_enabled)
    message(CHECK_FAIL "not found")
    if(pkgconfig_strategy_enabled)
      message(WARNING "LAPACKE could not be located with PKGCONFIG.")
      if(LAPACKE_WITH_PKGCONFIG_REASON STREQUAL "MISSING_PKGCONFIG")
        message(
          WARNING "Make sure that pkg-config executable is installed in your \
          environment.\n"
                  "On Ubuntu, it can be installed with:\n"
                  "  $ sudo apt install pkg-config\n"
                  "On mac OS, it can be installed with Homebrew with:\n"
                  "  $ brew install pkgconf\n"
                  "In conda environment, it can be installed with:\n"
                  "  $ conda install pkgconfig")
      elseif(LAPACKE_WITH_PKGCONFIG_REASON STREQUAL "MISSING_LAPACKE")
        message(
          WARNING
            "PkgConfig could not locate the file 'lapacke.pc'.\n"
            "If your LAPACK installation provides it, add its directory to \
            the PKG_CONFIG_PATH environment variable.\n"
            "It is usually located in the library install path, in the \
            'lib/pkgconfig' subdirectory.")
      elseif(LAPACKE_WITH_PKGCONFIG_REASON STREQUAL "STALE_LAPACKE_PC")
        message(
          WARNING
            "PkgConfig found a 'lapacke.pc' whose include directory no \
            longer exists — a stale file, typically installed into \
            site-packages (lib/pkgconfig or lib64/pkgconfig) by a previous \
            wheel build that fetched and bundled LAPACK.\n"
            "Delete the stale lapacke.pc/lapack.pc/blas.pc (and the bundled \
            lapack libs/headers next to them), or put the pkgconfig \
            directory of a real LAPACK install earlier on PKG_CONFIG_PATH.")
      endif()
    endif()
    if(cmake_strategy_enabled)
      message(
        WARNING
          "LAPACKE could not be located with CMake find_package() mechanism.\n"
          "If your LAPACK installation provides a 'lapacke-config.cmake' file \
          (or similar installed target file), add its path to the \
          CMAKE_PREFIX_PATH environment variable.\n"
          "It is usually located in the library install path, in the \
          'lib/cmake' subdirectory.")
    endif()
    if(fetch_strategy_enabled)
      message(
        WARNING "LAPACKE automatic fetching was enabled but somehow failed.\n"
                "CMake processing should have stop much sooner with a detailed \
                explanation of the failure.\nSee previous error messages.")
    endif()
    message(
      FATAL_ERROR
        "LAPACKE support is required but could not be satisfied.\n"
        "READ CAREFULLY PREVIOUS WARNINGS - \
        THEY SHOULD HELP YOU TO FIX THE ISSUE.")
  endif()

  # VI. Add message if lapacke detection is ignored
  message(CHECK_PASS "ignored \
   (GBT_LAPACKE_DETECT_WITH=${GBT_LAPACKE_DETECT_WITH} \
   and GBT_LAPACKE_FETCH=${GBT_LAPACKE_FETCH})")
  message(
    WARNING
      "LAPACKE detection strategies were disabled.\n"
      "Manually define GBT_LAPACKE_LIBS using pip "
      "--config-settings=cmake.define.GBT_LAPACKE_LIBS=value\n\n"
      "Make sure that the compiler can locate lapacke libraries (usually by "
      "adding their directory to "
      "the LIBRARY_PATH environment variable) and the header 'lapacke.h' "
      "(usually done by adding its directory to the CPATH environment "
      "variable).")
endfunction()



# apply_cpu_backend_common_options
# --------------------------------
#
# This method applies some common directive to CPU backend targets. It:
#
# * Expects a single "libname" argument
# * Expects the target to be named "gbt_cpu_${libname}"
# * Defines the LIBRARY_OUTPUT_DIRECTORY property
# * Defines the OUTPUT_NAME property
# * Installs the target in the CPU backend directory
# * Ensures the target includes the NumPy header directory
# * Disable NumPy deprecated API
#
# Usage example: apply_cpu_backend_common_options(pymatmul)
function(apply_cpu_backend_common_options libname pkg_name pkg_install is_static)
  if (is_static)
    set(STATIC_STR "_static")
  else()
    set(STATIC_STR "")
  endif()
  set(target_name "${pkg_install}_cpu_${libname}${STATIC_STR}")
  set_property(
    TARGET ${target_name}
    PROPERTY LIBRARY_OUTPUT_DIRECTORY
             "${BACKEND_BASE_OUTPUT_DIRECTORY}/${pkg_name}_backend_cpu")
  set_property(TARGET ${target_name} PROPERTY OUTPUT_NAME ${libname})
  set_property(TARGET ${target_name} PROPERTY POSITION_INDEPENDENT_CODE TRUE)
  install(TARGETS ${target_name} DESTINATION "${pkg_name}_backend_cpu")

  get_target_property(GBT_CXX_MARCH_OPT ${pkg_install} CXX_MARCH)
  if(GBT_CXX_MARCH_OPT)
    target_compile_options(${target_name} PRIVATE "${GBT_CXX_MARCH_OPT}")
  endif()
  if (NOT ${APPLE})
    target_compile_options(${target_name} PRIVATE -mno-avx512f)
  endif()
  target_include_directories(${target_name} PRIVATE ${Python_NumPy_INCLUDE_DIR})
  target_compile_definitions(${target_name}
                             PRIVATE NPY_NO_DEPRECATED_API=NPY_1_9_API_VERSION)
endfunction()

# enable_device_lto
# -----------------
#
# Link-time optimization of the GPU code of a target. Every .cu file is compiled
# on its own (CUDA_SEPARABLE_COMPILATION), and without this nothing is inlined
# from one file into another. With it nvcc also keeps an intermediate form of
# each file (lto_XX) and optimizes all of them together in the device link (-dlto).
# The price is a longer device link.
#
# Call it after CUDA_ARCHITECTURES is set. CMake leaves this optimization out
# without a message if that property is "native", "all" or "all-major", so these
# are replaced by the architectures that they stand for. Nothing happens for a
# target without .cu files, such as a Python module that links a static library.
#
# Usage example: enable_device_lto(gbt_gpu_pymatmul)
function(enable_device_lto target_name)
  get_target_property(sources ${target_name} SOURCES)
  if(NOT "${sources}" MATCHES "\\.cu(;|\$)")
    return()
  endif()
  if(CMAKE_VERSION VERSION_LESS 3.25)
    message(FATAL_ERROR "Link-time optimization of GPU code needs CMake 3.25.")
  endif()
  get_target_property(archs ${target_name} CUDA_ARCHITECTURES)
  if(archs STREQUAL "native")
    set(archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  elseif(archs STREQUAL "all")
    set(archs ${CMAKE_CUDA_ARCHITECTURES_ALL})
  elseif(archs STREQUAL "all-major")
    set(archs ${CMAKE_CUDA_ARCHITECTURES_ALL_MAJOR})
  endif()
  # without a GPU CMake puts the text "No CUDA devices found." into the native ones
  if(NOT "${archs}" MATCHES "^[0-9]")
    message(FATAL_ERROR "Link-time optimization of ${target_name}: there is no GPU \
here to take the architecture from. Name it, for example 80 or \"80;90\".")
  endif()
  set_target_properties(
    ${target_name} PROPERTIES CUDA_ARCHITECTURES "${archs}"
                              INTERPROCEDURAL_OPTIMIZATION ON)
  # The property is also meant for the host compiler: leave that one as it was.
  target_compile_options(${target_name}
                         PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-lto>)
  target_link_options(${target_name} PRIVATE $<HOST_LINK:-fno-lto>)
endfunction()

# apply_gpu_backend_common_options
# --------------------------------
#
# This method applies some common directive to GPU backend targets. It:
#
# * Expects a single "libname" argument
# * Expects the target to be named "gbt_gpu_${libname}"
# * Defines the LIBRARY_OUTPUT_DIRECTORY property
# * Defines the OUTPUT_NAME property
# * Installs the target in the GPU backend directory (e.g.
#   'gbt_backend_cuda12x')
# * Ensures the target includes the NumPy header directory
# * Disable NumPy deprecated API
# * Ensures the target links against CUDA libraries (cuBLAS, cuSPARSE, ...)
# * Defines the CUDA_ARCHITECTURE property
# * Turns on link-time optimization of the GPU code if HERE_CUDA_LTO is set
#
# Usage example: apply_gpu_backend_common_options(pymatmul)
function(apply_gpu_backend_common_options libname pkg_name pkg_install is_static)
  if (is_static)
    set(STATIC_STR "_static")
  else()
    set(STATIC_STR "")
  endif()
  set(target_name "${pkg_install}_gpu_${libname}${STATIC_STR}")
  set(backend_name "${pkg_name}_backend_cuda${CUDAToolkit_VERSION_MAJOR}x")
  set_property(
    TARGET ${target_name}
    PROPERTY LIBRARY_OUTPUT_DIRECTORY
             "${BACKEND_BASE_OUTPUT_DIRECTORY}/${backend_name}")
  set_property(TARGET ${target_name} PROPERTY OUTPUT_NAME ${libname})
  #find_package(CUB REQUIRED)
  install(TARGETS ${target_name} DESTINATION ${backend_name})

  target_include_directories(${target_name} PRIVATE ${Python_NumPy_INCLUDE_DIR})
  target_compile_definitions(${target_name}
                             PRIVATE NPY_NO_DEPRECATED_API=NPY_1_9_API_VERSION)
  target_link_libraries(${target_name} PUBLIC CUDA::cudart CUDA::cublas
                                              CUDA::cusparse) # CUB::CUB)
  set_property(TARGET ${target_name} PROPERTY CUDA_ARCHITECTURES
                                              ${HERE_CUDA_ARCH})
  
  set_property(TARGET ${target_name} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
  set_property(TARGET ${target_name} PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  set_property(TARGET ${target_name} PROPERTY POSITION_INDEPENDENT_CODE ON)  # -fPic
  target_compile_definitions(${target_name} PUBLIC __CUDA_COMPILATION__) 
  set_target_properties(${target_name} PROPERTIES LINKER_LANGUAGE CUDA)
  if(HERE_CUDA_LTO)
    enable_device_lto(${target_name})
  endif()

endfunction()
