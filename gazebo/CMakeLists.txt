cmake_minimum_required(VERSION 3.16)
project(EgoGazebo LANGUAGES CXX)
find_package(ignition-gazebo6 REQUIRED)
find_package(ignition-plugin1 REQUIRED COMPONENTS register)
find_package(ignition-transport11 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(assimp REQUIRED)
set(EMBREE "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/embree/usr")
add_library(ego_kb4 SHARED ego_kb4.cc)
target_compile_features(ego_kb4 PRIVATE cxx_std_17)
# Keep the parallel runtime mapped while its worker threads exit at shutdown.
target_link_options(ego_kb4 PRIVATE "LINKER:-z,nodelete")
target_include_directories(ego_kb4 PRIVATE "${EMBREE}/include" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ego_kb4 PRIVATE ignition-gazebo6::ignition-gazebo6
  ignition-plugin1::register ignition-transport11::ignition-transport11
  ${OpenCV_LIBS} assimp::assimp "${EMBREE}/lib/x86_64-linux-gnu/libembree3.so")
