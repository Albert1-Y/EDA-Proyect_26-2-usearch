// Prueba de la integracion con la API real de USearch.
// Mismo programa para HNSW y para alpha-CG (-DUSEARCH_USE_ALPHA_CG=1).
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace unum::usearch;

static int fallos = 0;
#define VERIFICAR(cond)                                                                                                \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("  FALLO linea %d: %s\n", __LINE__, #cond);                                                    \
            ++fallos;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main() {
#if USEARCH_USE_ALPHA_CG
    char const* nombre = "alpha-CG";
#else
    char const* nombre = "HNSW";
#endif
    std::size_t const dimension = 16, cantidad = 3000, consultas = 200, k = 10;

    std::mt19937 generador(1);
    std::uniform_real_distribution<float> coordenada(-1.0f, 1.0f);
    std::vector<float> datos(cantidad * dimension), preguntas(consultas * dimension);
    for (float& x : datos)
        x = coordenada(generador);
    for (float& x : preguntas)
        x = coordenada(generador);

    // ---- make + reserve + add ----
    metric_punned_t metrica(dimension, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_config_t config;
    config.connectivity = 16;
    auto creado = index_dense_t::make(metrica, config);
    VERIFICAR(bool(creado));
    index_dense_t indice = std::move(creado.index);
    indice.reserve(cantidad);
    for (std::size_t i = 0; i != cantidad; ++i) {
        auto agregado = indice.add(1000 + i, datos.data() + i * dimension);
        VERIFICAR(bool(agregado));
        if (!agregado)
            agregado.error.release();
    }
    VERIFICAR(indice.size() == cantidad);

#if USEARCH_USE_ALPHA_CG
    // ---- build (solo alpha-CG) ----
    if (auto error = indice.build()) {
        std::printf("build fallo: %s\n", error.what());
        error.release();
        return 1;
    }
#endif

    // ---- search vs exacto ----
    auto medir = [&](index_dense_t const& idx, char const* etiqueta) {
        std::size_t aciertos = 0, distancias = 0, saltos = 0;
        for (std::size_t i = 0; i != consultas; ++i) {
            float const* q = preguntas.data() + i * dimension;
            auto aproximado = idx.search(q, k);
            auto exacto = idx.search(q, k, index_dense_t::any_thread(), true);
            VERIFICAR(bool(aproximado) && bool(exacto));
            std::vector<default_key_t> claves_exactas(k), claves_aprox(k);
            exacto.dump_to(claves_exactas.data());
            aproximado.dump_to(claves_aprox.data());
            std::set<default_key_t> conjunto(claves_exactas.begin(), claves_exactas.begin() + exacto.size());
            for (std::size_t j = 0; j != aproximado.size(); ++j)
                aciertos += conjunto.count(claves_aprox[j]);
            distancias += aproximado.computed_distances;
            saltos += aproximado.visited_members;
        }
        double const recall = double(aciertos) / double(consultas * k);
        std::printf("  [%s] %-12s recall@%zu %.3f | distancias/consulta %.0f | nodos/consulta %.1f\n", nombre,
                    etiqueta, k, recall, double(distancias) / consultas, double(saltos) / consultas);
        return recall;
    };
    VERIFICAR(medir(indice, "original") > 0.9);

    // ---- remove: la clave deja de aparecer ----
    float const* p42 = datos.data() + 42 * dimension;
    VERIFICAR(indice.search(p42, 1)[0].member.key == 1042u);
    VERIFICAR(indice.remove(1042).completed == 1);
    VERIFICAR(!indice.contains(1042));
    auto sin_42 = indice.search(p42, 5);
    VERIFICAR(sin_42.size() == 5);
    VERIFICAR(!sin_42.contains(1042));

    // ---- save + load ----
    auto guardado = indice.save("prueba.usearch");
    VERIFICAR(bool(guardado));
    if (!guardado) {
        std::printf("save fallo: %s\n", guardado.error.what());
        guardado.error.release();
    }
    index_dense_t cargado;
    {
        auto recargado = index_dense_t::make("prueba.usearch");
        VERIFICAR(bool(recargado));
        if (!recargado) {
            std::printf("load fallo: %s\n", recargado.error.what());
            recargado.error.release();
            return 1;
        }
        cargado = std::move(recargado.index);
    }
    VERIFICAR(cargado.size() == indice.size());
    VERIFICAR(!cargado.contains(1042));
    VERIFICAR(cargado.contains(1043));
    VERIFICAR(medir(cargado, "cargado") > 0.9);

    // ---- reutilizar el slot borrado ----
    float lejano[16];
    for (float& x : lejano)
        x = 50;
    VERIFICAR(bool(cargado.add(777, lejano)));
#if USEARCH_USE_ALPHA_CG
    if (auto error = cargado.build()) {
        std::printf("build fallo: %s\n", error.what());
        error.release();
    }
#endif
    VERIFICAR(cargado.search(lejano, 1)[0].member.key == 777u);

    std::printf("[%s] %s\n", nombre, fallos ? "HAY FALLOS" : "todo bien");
    return fallos ? 1 : 0;
}
