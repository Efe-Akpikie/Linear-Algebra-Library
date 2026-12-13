cmake_minimum_required(VERSION 3.16)
project(LinearAlgebraLibrary VERSION 1.0.0 LANGUAGES CXX)
include(GNUInstallDirs)

add_library(linalg STATIC
    linear_algebra_lib.cpp matrix_advanced.cpp matrix_operations.cpp
    vector_geometry.cpp advanced_algorithms.cpp solvers.cpp eigen.cpp optimization.cpp)
add_library(linalg::linalg ALIAS linalg)
target_compile_features(linalg PUBLIC cxx_std_17)
target_include_directories(linalg PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(MSVC)
    target_compile_options(linalg PRIVATE /W4)
else()
    target_compile_options(linalg PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(LINALG_BUILD_EXAMPLES "Build the demonstration" ON)
if(LINALG_BUILD_EXAMPLES)
    add_executable(linear_algebra_demo main.cpp)
    target_link_libraries(linear_algebra_demo PRIVATE linalg::linalg)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(linalg_tests tests/test_linalg.cpp)
    target_link_libraries(linalg_tests PRIVATE linalg::linalg)
    add_test(NAME linalg_tests COMMAND linalg_tests)
endif()

install(TARGETS linalg EXPORT linalgTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/linalg DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT linalgTargets FILE linalgConfig.cmake NAMESPACE linalg::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/linalg)
