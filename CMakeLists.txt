cmake_minimum_required(VERSION 3.21)
project(cloe C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(FetchContent)

# ---- llama.cpp (carpeta ./llama.cpp ya clonada). Se compila estatico: un solo .exe, sin DLLs sueltas.
#      GPU (elegi una al configurar):  -DGGML_VULKAN=ON   o   -DGGML_CUDA=ON
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)    # motor de plantillas de chat (modos de pensamiento)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
add_subdirectory(llama.cpp)

# ---- SDL2 y Dear ImGui (se descargan solos la primera vez)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(SDL2 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git GIT_TAG release-2.30.10 GIT_SHALLOW TRUE)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.9 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(SDL2 imgui)

add_executable(cloe WIN32
    main.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer2.cpp
    ${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp)

if(WIN32)
    target_sources(cloe PRIVATE cloe.rc)     # icono del .exe (cloe.ico), se ve en el Explorador y en la barra de tareas
endif()

target_include_directories(cloe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    llama.cpp/include
    llama.cpp/ggml/include)

target_link_libraries(cloe PRIVATE llama-common llama SDL2::SDL2main SDL2::SDL2-static)

if(MSVC)
    target_compile_options(cloe PRIVATE /utf-8 /wd4996)      # acentos bien + silenciar avisos de funciones viejas
    target_compile_definitions(cloe PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# ---- Medidor de velocidad: prueba distintos gpu_layers (programa de consola aparte)
add_executable(cloe_bench bench.cpp)
target_include_directories(cloe_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} llama.cpp/include llama.cpp/ggml/include)
target_link_libraries(cloe_bench PRIVATE llama)
if(MSVC)
    target_compile_options(cloe_bench PRIVATE /utf-8 /wd4996)
    target_compile_definitions(cloe_bench PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
