cmake_minimum_required(VERSION 3.24)
project(cuda_stream_image_processor LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")

foreach(CONFIG Debug Release RelWithDebInfo MinSizeRel)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG} "${CMAKE_SOURCE_DIR}/bin")
endforeach()

add_executable(npp_image_processor
  src/main.cpp
  src/options.cpp
  src/image_data.cpp
  src/npp_image_processor.cpp)
target_include_directories(npp_image_processor PRIVATE include)
target_link_libraries(npp_image_processor PRIVATE CUDA::cudart CUDA::nppc CUDA::nppif)
