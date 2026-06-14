cmake_minimum_required(VERSION 3.20)
project(toy VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(-D_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING)

if(NOT CMAKE_PREFIX_PATH)
    if(WIN32)
        list(APPEND CMAKE_PREFIX_PATH
            "$ENV{USERPROFILE}/.csio-dev"
        )
    endif()
endif()

set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release "")
set(CMAKE_MAP_IMPORTED_CONFIG_MINSIZEREL Release "")

find_package(csio REQUIRED)
find_package(MLIR REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

file(GLOB GENERATED_SOURCES generated-src/*.cpp)
file(GLOB AST_SOURCES src/ast/*.cpp)
file(GLOB BUILDER_SOURCES src/builder/*.cpp)
file(GLOB DIALECT_SOURCES src/dialect/*.cpp)
file(GLOB MLIRGEN_SOURCES src/mlirgen/*.cpp)
file(GLOB LOWERING_SOURCES src/lowering/*.cpp)

# dump: scanner/parser/AST verification (no MLIR needed)
add_executable(dump
    src/main/dump.cpp
    ${GENERATED_SOURCES}
    ${AST_SOURCES}
    ${BUILDER_SOURCES}
)
target_include_directories(dump PUBLIC src generated-src)
target_link_libraries(dump PRIVATE csio::csio)

# toyc: compiler (needs MLIR)
add_executable(toyc
    src/main/toyc.cpp
    ${GENERATED_SOURCES}
    ${AST_SOURCES}
    ${BUILDER_SOURCES}
    ${DIALECT_SOURCES}
    ${MLIRGEN_SOURCES}
    ${LOWERING_SOURCES}
)
target_include_directories(toyc PUBLIC src generated-src)
set_source_files_properties(
    ${DIALECT_SOURCES} ${LOWERING_SOURCES} src/main/toyc.cpp
    PROPERTIES COMPILE_OPTIONS
    "$<$<CXX_COMPILER_ID:GNU,Clang>:-fno-rtti>$<$<CXX_COMPILER_ID:MSVC>:/GR->"
)
target_link_libraries(toyc PRIVATE
    csio::csio
    ${dialect_libs}
    ${conversion_libs}
    MLIRIR
    MLIRParser
    MLIRPass
    MLIRSupport
    MLIRTransforms
    MLIRTargetLLVMIRExport
    MLIRBuiltinToLLVMIRTranslation
    MLIRLLVMToLLVMIRTranslation
)
