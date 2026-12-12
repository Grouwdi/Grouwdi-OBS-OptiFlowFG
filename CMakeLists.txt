cmake_minimum_required(VERSION 3.28...3.30)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/common/bootstrap.cmake" NO_POLICY_SCOPE)

# The OptiFlowFG dock is its own small module: it is a Qt window, so it is built with OBS's own
# compiler and Qt (on GitHub's Windows builders), while the main plugin keeps its own build.
option(OPTIFLOWFG_DOCK "Build the OptiFlowFG dock module instead of the main plugin" OFF)
if(OPTIFLOWFG_DOCK)
  set(_name "${_name}-Dock")
  set(ENABLE_FRONTEND_API ON CACHE BOOL "" FORCE)
  set(ENABLE_QT ON CACHE BOOL "" FORCE)
endif()

project(${_name} VERSION ${_version})

option(ENABLE_FRONTEND_API "Use obs-frontend-api for UI functionality" OFF)
option(ENABLE_QT "Use Qt functionality" OFF)

include(compilerconfig)
include(defaults)
include(helpers)

add_library(${CMAKE_PROJECT_NAME} MODULE)

find_package(libobs REQUIRED)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE OBS::libobs)

if(ENABLE_FRONTEND_API)
  find_package(obs-frontend-api REQUIRED)
  target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE OBS::obs-frontend-api)
endif()

if(ENABLE_QT)
  find_package(Qt6 COMPONENTS Widgets Core)
  target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE Qt6::Core Qt6::Widgets)
  target_compile_options(
    ${CMAKE_PROJECT_NAME}
    PRIVATE $<$<C_COMPILER_ID:Clang,AppleClang>:-Wno-quoted-include-in-framework-header -Wno-comma>
  )
  set_target_properties(
    ${CMAKE_PROJECT_NAME}
    PROPERTIES AUTOMOC ON AUTOUIC ON AUTORCC ON
  )
endif()

if(OPTIFLOWFG_DOCK)
  target_sources(${CMAKE_PROJECT_NAME} PRIVATE src/dock/dock-module.cpp src/dock/dock-widget.cpp src/dock/dock-widget.hpp)
  target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE src)
  string(JSON _version_label GET ${buildspec} versionLabel)
  target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE OPTIFLOWFG_VERSION_LABEL="${_version_label}")
  set_target_properties_plugin(${CMAKE_PROJECT_NAME} PROPERTIES OUTPUT_NAME ${_name})
  return()
endif()

target_sources(
  ${CMAKE_PROJECT_NAME}
  PRIVATE src/plugin-main.c src/optiflowfg-api.c src/capture-smoother-filter.c src/sc-core.c src/sc-timing.c src/sc-flowmath.c
          src/sc-live.c
)

if(OS_WINDOWS)
  target_sources(${CMAKE_PROJECT_NAME} PRIVATE src/motion-smoother-filter.c src/sc-gpu.c src/sc-png.c src/nvenc-load.c)
  target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE third_party/cuda-shim third_party/ffnvcodec third_party/nvof)
  target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE dxguid advapi32)
endif()

set_target_properties_plugin(${CMAKE_PROJECT_NAME} PROPERTIES OUTPUT_NAME ${_name})
