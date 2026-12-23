cmake_minimum_required(VERSION 3.20)
project(SisalVulkan LANGUAGES CXX)

find_package(Vulkan REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(SisalVulkan Map.cpp)
target_include_directories(SisalVulkan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ../../src)
target_link_libraries(SisalVulkan PRIVATE Vulkan::Vulkan)
target_compile_options(SisalVulkan PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(sisal-vulkan-test ../../tests/gpu/host.cpp)
target_link_libraries(sisal-vulkan-test PRIVATE SisalVulkan)
target_compile_options(sisal-vulkan-test PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(sisal-vulkan-bench ../../bench/vulkan.cpp)
target_link_libraries(sisal-vulkan-bench PRIVATE SisalVulkan)
target_compile_options(sisal-vulkan-bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
