cmake_minimum_required(VERSION 3.14)

project(JordanInverse LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_executable(jordan main.cpp matrix.cpp jordan.cpp)
target_compile_options(jordan PRIVATE -O3)
target_link_libraries(jordan PRIVATE Threads::Threads)
