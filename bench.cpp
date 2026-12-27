// cloe_bench - prueba distintos gpu_layers y dice con cual genera mas rapido.
// Uso: cloe_bench [chats|works]
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "llama.h"
#include "chatstore.h"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <map>

static fs::path data_dir(Mode m) {
#ifdef _WIN32
    const wchar_t* base = _wgetenv(L"APPDATA");
    fs::path p = base ? fs::path(base) : fs::path(".");
#else
    const char* base = std::getenv("HOME");
    fs::path p = fs::path(base ? base : ".") / ".local" / "share";
#endif
    return p / "RealityStudios" / "Cloe" / (m == MODE_WORKS ? "Cloe Works" : m == MODE_HACKS ? "Cloe Hacks" : "Cloe Chats");
}

struct Speed { bool ok = false; double gen = 0, prompt = 0; };

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Carga el modelo con "layers" capas en la placa y mide lectura del prompt y generacion (2 pasadas)
static Speed measure(const std::string& model_path, int layers, int n_ctx, int* n_layer) {
    Speed s;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = layers;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) return s;
    if (n_layer) *n_layer = llama_model_n_layer(model);
    llama_context_params cp = llama_context_default_params();      // mismos hilos y ajustes que la app
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (ctx) {
        const llama_vocab* vocab = llama_model_get_vocab(model);
        std::string text;
        for (int i = 0; i < 40; ++i) text += "Explica con un ejemplo como funciona una computadora y para que sirve la memoria. ";
        std::vector<llama_token> toks(2048);
        int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, false);
        toks.resize(std::max(0, std::min(n, 400)));
        llama_sampler* smpl = llama_sampler_init_greedy();
        double tp = 0, tg = 0;
        int np = 0, ng = 0;
        s.ok = !toks.empty();
        for (int pass = -1; pass < 2 && s.ok; ++pass) {              // la pasada -1 es de calentamiento y no cuenta
            llama_memory_clear(llama_get_memory(ctx), true);
            std::vector<llama_token> in = toks;
            double t0 = now();
            if (llama_decode(ctx, llama_batch_get_one(in.data(), (int)in.size()))) { s.ok = false; break; }
            llama_synchronize(ctx);
            double t1 = now();
            const int want = pass < 0 ? 8 : 64;
            int done = 0;
            for (; done < want; ++done) {                            // se generan siempre la misma cantidad de tokens
                llama_token t = llama_sampler_sample(smpl, ctx, -1);
                if (llama_decode(ctx, llama_batch_get_one(&t, 1))) { s.ok = false; break; }
            }
            llama_synchronize(ctx);
            if (pass >= 0) { tp += t1 - t0; np += (int)toks.size(); tg += now() - t1; ng += done; }
        }
        llama_sampler_free(smpl);
        llama_free(ctx);
        if (s.ok) { s.gen = ng / std::max(tg, 1e-6); s.prompt = np / std::max(tp, 1e-6); }
    }
    llama_model_free(model);
    return s;
}

static bool save_layers(const fs::path& file, int layers) {
    std::istringstream in(read_text_file(file));
    std::string line, out;
    bool found = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (trim_copy(line).rfind("gpu_layers", 0) == 0) { line = "gpu_layers=" + std::to_string(layers); found = true; }
        out += line + "\n";
    }
    if (!found) out += "gpu_layers=" + std::to_string(layers) + "\n";
    return write_text_file(file, out);
}

static std::string ask(const char* q) {
    std::printf("%s", q);
    std::fflush(stdout);
    std::string s;
    std::getline(std::cin, s);
    return trim_copy(s);
}

static int finish(int code) { ask("\nApretá Enter para salir."); return code; }

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::string which = argc > 1 ? argv[1] : ask("¿Qué modelo probar? 1 = Cloe Chats, 2 = Cloe Works, 3 = Cloe Hacks: ");
    const Mode mode = (which == "2" || which == "works") ? MODE_WORKS : (which == "3" || which == "hacks") ? MODE_HACKS : MODE_CHATS;
    const fs::path dir = data_dir(mode), cfg_file = dir / "config.ini";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const Config cfg = load_config(cfg_file, mode);

    fs::path name = fs::u8path(cfg.model), found;
    for (const fs::path& base : {fs::path(), fs::current_path(), fs::absolute(argv[0]).parent_path(),
                                 fs::absolute(argv[0]).parent_path().parent_path().parent_path()}) {
        const fs::path c = base.empty() ? name : base / name;
        if (fs::is_regular_file(c, ec)) { found = c; break; }
    }
    if (found.empty()) { std::printf("No encontré el modelo '%s'. Ejecutalo desde C:\\Cloe.\n", cfg.model.c_str()); return finish(1); }

    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    ggml_backend_load_all();
    if (!llama_supports_gpu_offload())
        std::printf("\nAVISO: este programa se compiló SIN soporte de placa de video.\n"
                    "Todos los valores van a dar casi lo mismo. Compilá con -DGGML_VULKAN=ON o -DGGML_CUDA=ON.\n");

    const std::string path = found.u8string();
    const int n_ctx = cfg.context + 1500;                              // igual que la app: chat + prompt de identidad
    const std::string modo = ask("\n¿Probar TODAS las capas una por una? Tarda bastante más. (s/n): ");
    const bool every = modo == "s" || modo == "S";
    std::map<int, Speed> res;
    int n_layer = 0;
    auto test = [&](int layers) {
        if (layers < 0 || (n_layer && layers > n_layer + 1) || res.count(layers)) return;
        std::printf("  gpu_layers=%-3d ... ", layers);
        std::fflush(stdout);
        const Speed s = measure(path, layers, n_ctx, &n_layer);
        res[layers] = s;
        if (s.ok) std::printf("%6.1f tokens/s   (lectura %.0f)\n", s.gen, s.prompt);
        else std::printf("no entra o falló\n");
    };
    auto best = [&] {
        int b = -1;
        for (const auto& r : res)
            if (r.second.ok && (b < 0 || r.second.gen > res[b].gen)) b = r.first;
        return b;
    };

    std::printf("\nModelo: %s\nCerrá Cloe y otros programas pesados mientras mide.\n\n", path.c_str());
    test(0);
    if (!n_layer) { std::printf("No pude cargar el modelo.\n"); return finish(1); }
    const int all = n_layer + 1;                                       // todas las capas mas la de salida
    std::printf("  (el modelo tiene %d capas: desde %d en adelante es lo mismo que \"todas\")\n", n_layer, all);
    if (every) {
        for (int l = 1; l <= all; ++l) test(l);
    } else {
        for (int l : {all / 4, all / 2, all * 3 / 4, all - 4, all - 2, all - 1, all}) test(l);
        for (int step : {3, 1}) {                                      // afinar alrededor del mejor
            const int b = best();
            if (b < 0) break;
            test(b - step);
            test(b + step);
        }
    }

    const int top = best();
    if (top >= 0) {
        std::printf("\n  gpu_layers   tokens/s\n  ----------   --------\n");
        for (const auto& r : res) {
            if (!r.second.ok) { std::printf("  %10d   no entra\n", r.first); continue; }
            const int bar = (int)(r.second.gen / res[top].gen * 30.0 + 0.5);
            std::printf("  %10d   %8.1f  %s%s\n", r.first, r.second.gen, std::string(bar, '#').c_str(), r.first == top ? "  <- el mejor" : "");
        }
    }

    const int b = best();
    if (b < 0) { std::printf("\nNo pude medir ninguno.\n"); return finish(1); }
    std::printf("\nEl más rápido: gpu_layers=%d  (%.1f tokens/s)\n", b, res[b].gen);
    for (const auto& r : res)
        if (r.first != b && r.second.ok && r.second.gen > res[b].gen * 0.95)
            std::printf("  gpu_layers=%d quedó casi igual (%.1f)\n", r.first, r.second.gen);

    const std::string yes = ask("\n¿Guardarlo en el config.ini? (s/n): ");
    if (yes == "s" || yes == "S")
        std::printf(save_layers(cfg_file, b) ? "Guardado. Volvé a iniciar ese Cloe para usarlo.\n" : "No pude guardar.\n");
    return finish(0);
}
