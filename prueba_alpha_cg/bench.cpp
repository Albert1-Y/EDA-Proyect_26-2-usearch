// Benchmark con datasets en formato .fvecs / .ivecs.
// El mismo codigo genera bench_hnsw y bench_alpha_cg (-DUSEARCH_USE_ALPHA_CG=1).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <usearch/index_dense.hpp>

#if USEARCH_USE_ALPHA_CG
#include <omp.h>
#endif

using namespace unum::usearch;

#if USEARCH_USE_ALPHA_CG
static char const* const GRAFO = "alpha-CG";
#else
static char const* const GRAFO = "HNSW";
#endif

static char const* const AYUDA =
    "Uso: bench --base base.fvecs --consultas query.fvecs [opciones]\n"
    "  --gt archivo.ivecs     vecinos exactos (si falta, se calculan)\n"
    "  --nombre sift1m        nombre del dataset para el CSV\n"
    "  --n 100000             usar solo las primeras n filas de la base\n"
    "  --nq 1000              usar solo las primeras nq consultas\n"
    "  --M 32                 vecinos por nodo\n"
    "  --ef 16,32,64,128      anchos de busqueda a probar\n"
    "  --ef-rango 50:2000:50  o bien: n valores geometricos entre a y b\n"
    "  --k 10                 vecinos pedidos\n"
    "  --metrica l2           l2 o cos\n"
    "  --guardar x.usearch    guardar el indice construido\n"
    "  --cargar x.usearch     cargar un indice guardado (no construye)\n"
    "  --csv res.csv          agregar los resultados a un CSV\n";

// ---------------- opciones ----------------

struct Opciones {
    std::string base, consultas, gt, nombre, metrica = "l2", guardar, cargar, csv;
    std::size_t n = 0, nq = 0, M = 32, k = 10; // n = 0 y nq = 0: todo el archivo
    std::vector<std::size_t> ef = {16, 32, 64, 128, 256};
};

// n valores entre a y b con razon constante (redondeados y sin repetir)
static std::vector<std::size_t> rango_geometrico(std::string const& texto) {
    std::size_t a = 0, b = 0, n = 0;
    char separador1 = 0, separador2 = 0;
    std::stringstream lector(texto);
    if (!(lector >> a >> separador1 >> b >> separador2 >> n) || separador1 != ':' || separador2 != ':' || !a ||
        b < a || n < 2)
        throw std::runtime_error("--ef-rango debe ser a:b:n, con 0 < a <= b y n >= 2");
    std::vector<std::size_t> valores;
    double const razon = std::pow(double(b) / double(a), 1.0 / double(n - 1));
    for (std::size_t i = 0; i != n; ++i) {
        std::size_t const valor = static_cast<std::size_t>(std::llround(double(a) * std::pow(razon, double(i))));
        if (valores.empty() || valor > valores.back())
            valores.push_back(valor);
    }
    return valores;
}

static Opciones leer_opciones(int argc, char** argv) {
    Opciones o;
    for (int i = 1; i < argc; i += 2) {
        std::string const nombre = argv[i];
        if (i + 1 >= argc)
            throw std::runtime_error("falta el valor de " + nombre);
        std::string const valor = argv[i + 1];
        if (nombre == "--base") o.base = valor;
        else if (nombre == "--consultas") o.consultas = valor;
        else if (nombre == "--gt") o.gt = valor;
        else if (nombre == "--nombre") o.nombre = valor;
        else if (nombre == "--metrica") o.metrica = valor;
        else if (nombre == "--guardar") o.guardar = valor;
        else if (nombre == "--cargar") o.cargar = valor;
        else if (nombre == "--csv") o.csv = valor;
        else if (nombre == "--n") o.n = std::stoull(valor);
        else if (nombre == "--nq") o.nq = std::stoull(valor);
        else if (nombre == "--M") o.M = std::stoull(valor);
        else if (nombre == "--k") o.k = std::stoull(valor);
        else if (nombre == "--ef-rango") o.ef = rango_geometrico(valor);
        else if (nombre == "--ef") {
            o.ef.clear();
            std::stringstream lista(valor);
            for (std::string parte; std::getline(lista, parte, ',');)
                o.ef.push_back(std::stoull(parte));
        } else
            throw std::runtime_error("opcion desconocida: " + nombre);
    }
    if (o.base.empty() || o.consultas.empty())
        throw std::runtime_error("faltan --base y --consultas");
    if (o.metrica != "l2" && o.metrica != "cos")
        throw std::runtime_error("--metrica debe ser l2 o cos");
    if (!o.k || o.ef.empty())
        throw std::runtime_error("--k y --ef no pueden estar vacios");
    if (o.nombre.empty())
        o.nombre = std::filesystem::path(o.base).stem().string();
    return o;
}

// ---------------- lectura de archivos ----------------

template <class T> struct Matriz {
    std::vector<T> datos;
    std::size_t filas = 0, columnas = 0;
    T const* fila(std::size_t i) const { return datos.data() + i * columnas; }
};

// Formato: por cada fila, un int32 con la dimension y despues los valores (float o int32).
template <class T> static Matriz<T> leer_vecs(std::string const& ruta, std::size_t maximo) {
    std::ifstream archivo(ruta, std::ios::binary);
    if (!archivo)
        throw std::runtime_error("no se pudo abrir " + ruta);
    Matriz<T> m;
    std::int32_t dimension = 0;
    while ((!maximo || m.filas < maximo) && archivo.read(reinterpret_cast<char*>(&dimension), sizeof(dimension))) {
        if (dimension <= 0 || (m.filas && static_cast<std::size_t>(dimension) != m.columnas))
            throw std::runtime_error("dimension invalida en " + ruta);
        m.columnas = static_cast<std::size_t>(dimension);
        m.datos.resize(m.datos.size() + m.columnas);
        if (!archivo.read(reinterpret_cast<char*>(m.datos.data() + m.filas * m.columnas), m.columnas * sizeof(T)))
            throw std::runtime_error("archivo cortado: " + ruta);
        ++m.filas;
    }
    if (!m.filas)
        throw std::runtime_error("archivo vacio: " + ruta);
    return m;
}

// ---------------- indice ----------------

// error_t lanza una excepcion si no se lee: se libera antes de lanzar la nuestra
template <class Resultado> static void revisar(Resultado&& resultado, char const* paso) {
    if (!resultado) {
        char const* mensaje = resultado.error.release();
        throw std::runtime_error(std::string(paso) + ": " + (mensaje ? mensaje : "error"));
    }
}

static double segundos_desde(std::chrono::steady_clock::time_point inicio) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - inicio).count();
}

static std::vector<default_key_t> buscar(index_dense_t const& indice, float const* consulta, std::size_t k, bool exacta,
                                         std::size_t* distancias = nullptr, std::size_t* nodos = nullptr) {
    auto resultado = indice.search(consulta, k, index_dense_t::any_thread(), exacta);
    revisar(resultado, "search");
    std::vector<default_key_t> claves(k);
    claves.resize(resultado.dump_to(claves.data())); // resultado.size() <= k
    if (distancias)
        *distancias += resultado.computed_distances;
    if (nodos)
        *nodos += resultado.visited_members;
    return claves;
}

static void ejecutar(Opciones const& o) {
    Matriz<float> const base = leer_vecs<float>(o.base, o.n);
    Matriz<float> const consultas = leer_vecs<float>(o.consultas, o.nq);
    if (base.columnas != consultas.columnas)
        throw std::runtime_error("la base y las consultas tienen distinta dimension");
    std::printf("[%s] %s: base %zu x %zu | consultas %zu | k %zu\n", GRAFO, o.nombre.c_str(), base.filas,
                base.columnas, consultas.filas, o.k);

#if USEARCH_USE_ALPHA_CG
    int const hilos_indexado = omp_get_max_threads();
#else
    int const hilos_indexado = 1; // add() de HNSW se llama en un solo hilo
#endif

    index_dense_t indice;
    double segundos_indexado = 0;
    if (!o.cargar.empty()) {
        auto cargado = index_dense_t::make(o.cargar.c_str());
        revisar(cargado, "cargar");
        indice = std::move(cargado.index);
        if (indice.dimensions() != base.columnas || indice.size() != base.filas)
            throw std::runtime_error("el indice guardado no corresponde a esta base (revisa --n)");
        std::printf("indice cargado de %s (M y metrica son los del archivo)\n", o.cargar.c_str());
    } else {
        metric_kind_t const tipo = o.metrica == "cos" ? metric_kind_t::cos_k : metric_kind_t::l2sq_k;
        metric_punned_t metrica(base.columnas, tipo, scalar_kind_t::f32_k);
        index_dense_config_t config;
        config.connectivity = o.M;
        auto creado = index_dense_t::make(metrica, config);
        revisar(creado, "make");
        indice = std::move(creado.index);
        indice.reserve(base.filas);

        // copy_vector = false: el indice usa los vectores de `base` sin copiarlos (ahorra memoria)
        auto inicio = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i != base.filas; ++i) // la clave es el numero de fila
            revisar(indice.add(i, base.fila(i), index_dense_t::any_thread(), false), "add");
        double const segundos_add = segundos_desde(inicio);
        std::printf("add:   %.2f s\n", segundos_add);
        segundos_indexado = segundos_add;

#if USEARCH_USE_ALPHA_CG
        inicio = std::chrono::steady_clock::now();
        if (auto error = indice.build())
            throw std::runtime_error(std::string("build: ") + error.release());
        double const segundos_build = segundos_desde(inicio);
        std::printf("build: %.2f s (%d hilos)\n", segundos_build, hilos_indexado);
        segundos_indexado += segundos_build;
#endif
        std::fflush(stdout);
        if (!o.guardar.empty()) {
            revisar(indice.save(o.guardar.c_str()), "guardar");
            std::printf("indice guardado en %s\n", o.guardar.c_str());
        }
    }

    // Vecinos exactos: del archivo, o calculados con la busqueda exacta del propio indice.
    // El archivo solo sirve si se usa la base completa.
    std::vector<std::vector<default_key_t>> exactos(consultas.filas);
    if (!o.gt.empty() && !o.n) {
        Matriz<std::int32_t> const gt = leer_vecs<std::int32_t>(o.gt, consultas.filas);
        if (gt.filas < consultas.filas || gt.columnas < o.k)
            throw std::runtime_error("el groundtruth tiene menos filas o columnas de las necesarias");
        for (std::size_t i = 0; i != consultas.filas; ++i)
            for (std::size_t j = 0; j != o.k; ++j)
                exactos[i].push_back(static_cast<default_key_t>(gt.fila(i)[j]));
    } else {
        std::printf("calculando vecinos exactos...\n");
        for (std::size_t i = 0; i != consultas.filas; ++i)
            exactos[i] = buscar(indice, consultas.fila(i), o.k, true);
    }

    std::ofstream csv;
    if (!o.csv.empty()) {
        std::filesystem::path const ruta(o.csv);
        if (ruta.has_parent_path())
            std::filesystem::create_directories(ruta.parent_path());
        bool const nuevo = !std::filesystem::exists(ruta);
        csv.open(ruta, std::ios::app);
        if (!csv)
            throw std::runtime_error("no se pudo escribir " + o.csv);
        if (nuevo)
            csv << "metodo,dataset,n,dim,metrica,M,k,ef,recall,ndc,nodos,qps,latencia_ms,seg_indexado,hilos_indexado\n";
    }

    // calentamiento: algunas busquedas sin medir, para que los datos ya esten en cache
    indice.change_expansion_search(o.ef.front());
    for (std::size_t i = 0; i != (std::min)(consultas.filas, std::size_t{200}); ++i)
        buscar(indice, consultas.fila(i), o.k, false);

    std::printf("\n%6s %10s %12s %10s %10s %12s\n", "ef", "recall", "distancias", "nodos", "QPS", "latencia_ms");
    for (std::size_t ef : o.ef) {
        indice.change_expansion_search(ef);
        std::vector<std::vector<default_key_t>> hallados(consultas.filas);
        std::size_t distancias = 0, nodos = 0;
        auto const inicio = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i != consultas.filas; ++i) // un solo hilo, una consulta a la vez
            hallados[i] = buscar(indice, consultas.fila(i), o.k, false, &distancias, &nodos);
        double const segundos = segundos_desde(inicio);

        std::size_t aciertos = 0, total = 0;
        for (std::size_t i = 0; i != consultas.filas; ++i) {
            std::set<default_key_t> const correctos(exactos[i].begin(), exactos[i].end());
            for (default_key_t clave : hallados[i])
                aciertos += correctos.count(clave);
            total += correctos.size();
        }
        double const q = static_cast<double>(consultas.filas);
        double const recall = static_cast<double>(aciertos) / static_cast<double>(total);
        double const latencia_ms = 1000.0 * segundos / q;
        std::printf("%6zu %10.4f %12.0f %10.1f %10.0f %12.4f\n", ef, recall, distancias / q, nodos / q, q / segundos,
                    latencia_ms);
        std::fflush(stdout);
        if (csv) {
            csv << GRAFO << ',' << o.nombre << ',' << base.filas << ',' << base.columnas << ',' << o.metrica << ','
                << indice.connectivity() << ',' << o.k << ',' << ef << ',' << recall << ',' << distancias / q << ','
                << nodos / q << ',' << q / segundos << ',' << latencia_ms << ',' << segundos_indexado << ','
                << hilos_indexado << '\n';
            csv.flush();
        }
    }
}

int main(int argc, char** argv) {
    try {
        ejecutar(leer_opciones(argc, argv));
    } catch (std::exception const& error) {
        std::fprintf(stderr, "ERROR: %s\n\n%s", error.what(), AYUDA);
        return 1;
    }
    return 0;
}
