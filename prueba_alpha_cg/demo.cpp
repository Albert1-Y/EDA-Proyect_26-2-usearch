// Demo simple de USearch con el grafo alpha-CG.
//   demo                        -> usa puntos al azar
//   demo datos\base.fvecs       -> usa un dataset
#include <iostream> // va antes de usearch: asi se puede poner std::cout dentro de sus headers
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace unum::usearch;

// Lee un .fvecs. Si no se pasa archivo, genera 1000 puntos de 16 dimensiones.
std::vector<float> cargar_datos(char const* ruta, std::size_t& dimension) {
    std::vector<float> datos;
    if (!ruta) {
        dimension = 16;
        datos.resize(1000 * dimension);
        for (float& x : datos)
            x = static_cast<float>(std::rand()) / RAND_MAX;
        return datos;
    }
    std::ifstream archivo(ruta, std::ios::binary);
    std::int32_t d = 0;
    while (archivo.read(reinterpret_cast<char*>(&d), sizeof(d))) {
        dimension = static_cast<std::size_t>(d);
        datos.resize(datos.size() + dimension);
        archivo.read(reinterpret_cast<char*>(datos.data() + datos.size() - dimension), dimension * sizeof(float));
    }
    if (datos.empty()) {
        std::cout << "No se pudo leer " << ruta << "\n";
        std::exit(1);
    }
    return datos;
}

int main(int argc, char** argv) {
    // 1. Datos
    std::size_t dimension = 0;
    std::vector<float> datos = cargar_datos(argc > 1 ? argv[1] : nullptr, dimension);
    std::size_t const cantidad = datos.size() / dimension;
    std::cout << "datos: " << cantidad << " vectores de " << dimension << " dimensiones\n";

    // 2. Crear el indice
    metric_punned_t metrica(dimension, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_t indice = index_dense_t::make(metrica);
    indice.reserve(cantidad);

    // 3. Agregar los vectores (la clave es el numero de fila)
    std::cout << "agregando...\n";
    for (std::size_t i = 0; i != cantidad; ++i)
        indice.add(i, datos.data() + i * dimension);

    // 4. Construir el grafo
#if USEARCH_USE_ALPHA_CG
    std::cout << "construyendo el grafo alpha-CG...\n";
    indice.build();
#endif

    // 5. Buscar: los 5 vecinos del primer vector
    std::cout << "buscando...\n";
    auto resultado = indice.search(datos.data(), 5);
    for (std::size_t i = 0; i != resultado.size(); ++i)
        std::cout << "  clave " << static_cast<std::uint64_t>(resultado[i].member.key) << "  distancia "
                  << resultado[i].distance << "\n";
    std::cout << "distancias calculadas: " << resultado.computed_distances << "\n";

    // 6. Borrar y volver a buscar
    indice.remove(0);
    auto despues = indice.search(datos.data(), 1);
    std::cout << "tras borrar la clave 0, la mas cercana es " << static_cast<std::uint64_t>(despues[0].member.key)
              << "\n";
    return 0;
}
