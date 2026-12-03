cmake_minimum_required(VERSION 3.16)
project(HPSR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(HPSR_ENABLE_OPENMP "Enable OpenMP support" ON)
option(HPSR_ENABLE_NATIVE "Enable -march=native" ON)
option(HPSR_ENABLE_AVX2_FMA "Explicitly enable -mavx2 -mfma when HPSR_ENABLE_NATIVE=OFF" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

# Biblioteca central do HPSR: adicione novos .cc aqui conforme separar as implementações
set(HPSR_LIB_SOURCES
    # Exemplo futuro:
    # ast.cc
    # jit.cc
    # lbgfs.cc
    # sr.cc
)

if(HPSR_LIB_SOURCES)
    add_library(hpsr_lib STATIC ${HPSR_LIB_SOURCES})
else()
    # Biblioteca de interface enquanto tudo ainda está header-only
    add_library(hpsr_lib INTERFACE)
endif()

target_include_directories(hpsr_lib INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(hpsr_lib INTERFACE
        -Wall -Wextra -Wpedantic
    )

    if(HPSR_ENABLE_NATIVE)
        target_compile_options(hpsr_lib INTERFACE -march=native)
    elseif(HPSR_ENABLE_AVX2_FMA)
        target_compile_options(hpsr_lib INTERFACE -mavx2 -mfma)
    endif()

    target_compile_options(hpsr_lib INTERFACE
        $<$<CONFIG:Release>:-O3 -DNDEBUG>
        $<$<CONFIG:RelWithDebInfo>:-O2 -g -DNDEBUG>
        $<$<CONFIG:Debug>:-O0 -g3>
    )
endif()

if(HPSR_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(hpsr_lib INTERFACE OpenMP::OpenMP_CXX)
    endif()
endif()

add_executable(hpsr main.cc)
target_link_libraries(hpsr PRIVATE hpsr_lib)

add_executable(hpsr_bench bench.cc)
target_link_libraries(hpsr_bench PRIVATE hpsr_lib)
