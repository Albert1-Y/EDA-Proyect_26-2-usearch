cmake_minimum_required(VERSION 3.16)
project(prueba_alpha_cg CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# runtime estatico: los .exe corren en otra PC sin instalar Visual Studio
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# alpha-CG construye el grafo con varios hilos
find_package(OpenMP REQUIRED)

# cada fuente genera dos ejecutables: uno con HNSW y otro con alpha-CG
foreach(fuente prueba bench demo)
  add_executable(${fuente}_hnsw ${fuente}.cpp)
  target_include_directories(${fuente}_hnsw PRIVATE ../include)

  add_executable(${fuente}_alpha_cg ${fuente}.cpp)
  target_include_directories(${fuente}_alpha_cg PRIVATE ../include)
  target_compile_definitions(${fuente}_alpha_cg PRIVATE USEARCH_USE_ALPHA_CG=1)
  target_link_libraries(${fuente}_alpha_cg PRIVATE OpenMP::OpenMP_CXX)
endforeach()
