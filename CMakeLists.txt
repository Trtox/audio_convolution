cmake_minimum_required(VERSION 3.20)
project(Convolution CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Without this a plain `cmake ..` builds with no optimization at all, which is
# meaningless for a performance project.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
	set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

# Apple Clang ships without an OpenMP runtime, and CMake's FindOpenMP does not
# look inside Homebrew, so point it at libomp before searching.
if(APPLE AND NOT OpenMP_CXX_FLAGS)
	find_program(BREW_EXECUTABLE brew)
	if(BREW_EXECUTABLE)
		execute_process(
			COMMAND ${BREW_EXECUTABLE} --prefix libomp
			OUTPUT_VARIABLE LIBOMP_PREFIX
			OUTPUT_STRIP_TRAILING_WHITESPACE
			ERROR_QUIET)
	endif()
	if(LIBOMP_PREFIX AND EXISTS "${LIBOMP_PREFIX}/include/omp.h")
		set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
		set(OpenMP_CXX_LIB_NAMES "omp")
		find_library(OpenMP_omp_LIBRARY NAMES omp HINTS "${LIBOMP_PREFIX}/lib")
	endif()
endif()

find_package(OpenMP COMPONENTS CXX)
if(NOT OpenMP_CXX_FOUND)
	message(FATAL_ERROR
		"OpenMP not found.\n"
		"  macOS:  brew install libomp   (or: brew install gcc, then -DCMAKE_CXX_COMPILER=g++-15)\n"
		"  Linux:  install libomp-dev / libgomp")
endif()

add_library(convolution_core STATIC
	src/wav.cpp
	src/convolution.cpp
	src/cli.cpp
)
target_include_directories(convolution_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(convolution_core PUBLIC OpenMP::OpenMP_CXX)

# -march=native mirrors what the benchmark scripts use.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
if(HAS_MARCH_NATIVE)
	target_compile_options(convolution_core PUBLIC -march=native)
else()
	check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
	if(HAS_MCPU_NATIVE)
		target_compile_options(convolution_core PUBLIC -mcpu=native)
	endif()
endif()

add_executable(Convolution main.cpp)
target_link_libraries(Convolution PRIVATE convolution_core)

add_executable(wav_generator src/utilities/wav_generator.cpp)
target_link_libraries(wav_generator PRIVATE convolution_core)

add_executable(wav_compare src/utilities/wav_compare.cpp)
target_link_libraries(wav_compare PRIVATE convolution_core)
