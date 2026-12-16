cmake_minimum_required(VERSION 3.16)
project(HPSR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(HPSR_ENABLE_LTO "Habilita Link-Time Optimization (IPO) em Release" OFF)
option(HPSR_VEC_REPORT "Imprime relatorio de vetorizacao do compilador para rpn_eval.cpp" OFF)

find_package(OpenMP REQUIRED)
find_package(asmjit QUIET)

set(HPSR_CORE_SOURCES
    src/ast.cpp
    src/jit.cpp
    src/lbfgs.cpp
    src/bfgs.cpp
    src/nelder_mead.cpp
    src/rpn_eval.cpp
    src/sr.cpp
    src/utils.cpp
)

add_library(hpsr_lib STATIC ${HPSR_CORE_SOURCES})
target_include_directories(hpsr_lib PUBLIC src)
target_link_libraries(hpsr_lib PUBLIC OpenMP::OpenMP_CXX m ${CMAKE_DL_LIBS})

if(asmjit_FOUND)
    target_link_libraries(hpsr_lib PUBLIC asmjit::asmjit)
    target_compile_definitions(hpsr_lib PUBLIC HPSR_HAS_ASMJIT=1)
endif()

# Flags de otimizacao propagadas via PUBLIC para que AST, RPN-L1 e benchmarks
# usem exatamente a mesma ISA alvo e libmvec (sem -ffast-math para manter NaN/Inf seguros)
target_compile_options(hpsr_lib PUBLIC
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-march=native>
    $<$<CONFIG:Release>:-fno-math-errno>
    $<$<CONFIG:Release>:-fno-trapping-math>
    PRIVATE
    -Wall
    -Wextra
)
# Libera as declaracoes libmvec de <bits/math-vector.h> apenas no avaliador RPN-L1
set_source_files_properties(src/rpn_eval.cpp PROPERTIES
    COMPILE_OPTIONS "$<$<CONFIG:Release>:-ffast-math>"
)

if(HPSR_VEC_REPORT)
    set_source_files_properties(src/rpn_eval.cpp PROPERTIES
        COMPILE_OPTIONS "-fopt-info-vec-optimized"
    )
endif()

add_executable(hpsr src/main.cpp)
target_link_libraries(hpsr PRIVATE hpsr_lib)

add_executable(hpsr_bench src/bench.cpp)
target_link_libraries(hpsr_bench PRIVATE hpsr_lib)

add_executable(test_jit_modes src/tests/test_jit_modes.cpp)
target_link_libraries(test_jit_modes PRIVATE hpsr_lib)

add_executable(test_srbench_feynman src/tests/test_srbench_feynman.cpp)
target_link_libraries(test_srbench_feynman PRIVATE hpsr_lib)

if(HPSR_ENABLE_LTO AND CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_ok OUTPUT ipo_err)
    if(ipo_ok)
        set_target_properties(hpsr_lib hpsr hpsr_bench test_jit_modes test_srbench_feynman PROPERTIES
            INTERPROCEDURAL_OPTIMIZATION TRUE
        )
    else()
        message(WARNING "LTO nao suportado: ${ipo_err}")
    endif()
endif()
