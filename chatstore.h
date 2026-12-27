// chatstore.h - Chats guardados, configuracion y nombres. Sin dependencias externas.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------- Modos
// Cada modo tiene su modelo, su config.ini, su system.txt, su ui.ini y sus chats.
enum Mode { MODE_CHATS = 0, MODE_WORKS = 1, MODE_HACKS = 2 };

// ---------------------------------------------------------------- Chats

struct Msg  { std::string role, text, reasoning; };   // role: "user", "assistant" o "summary"; reasoning: lo que penso Cloe (opcional)
struct Chat { std::string name; std::vector<Msg> msgs; std::string pending; int pending_think = 0; };   // pending: respuesta a medias (pausada)
// Msg.role tambien puede ser "tool": resultado de una herramienta de Cloe Works
struct ChatInfo { std::string name; fs::file_time_type mtime; };

inline std::string escape_text(const std::string& s) {
    std::string o; o.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '\\')      o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') {}               // se descarta
        else                o += c;
    }
    return o;
}

inline std::string unescape_text(const std::string& s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char n = s[i + 1];
            if (n == 'n')       { o += '\n'; ++i; }
            else if (n == '\\') { o += '\\'; ++i; }
            else                { o += s[i]; }
        } else o += s[i];
    }
    return o;
}

inline std::string trim_copy(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) ++a;
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Corta un string UTF-8 sin partir un caracter por la mitad
inline std::string utf8_cut(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t n = max_bytes;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) --n;
    return s.substr(0, n);
}

// Nombre valido como archivo en Windows
inline std::string safe_name(const std::string& in, size_t max_bytes = 60) {
    std::string o;
    bool last_space = false;
    for (unsigned char c : in) {
        if (c < 32 || std::strchr("<>:\"/\\|?*", c)) c = ' ';
        if (c == ' ') { if (last_space) continue; last_space = true; }
        else last_space = false;
        o += (char)c;
    }
    o = utf8_cut(o, max_bytes);
    while (!o.empty() && (o.back() == ' ' || o.back() == '.')) o.pop_back();
    while (!o.empty() && o.front() == ' ') o.erase(o.begin());
    if (o.empty()) o = "Chat";
    return o;
}

inline fs::path chat_path(const fs::path& dir, const std::string& name) {
    return dir / fs::u8path(name + ".chat");
}

inline std::string timestamp_name() {
    std::time_t t = std::time(nullptr);
    char buf[64];
    std::strftime(buf, sizeof(buf), "Chat %Y-%m-%d %H.%M", std::localtime(&t));
    return buf;
}

// Si "name" ya existe, devuelve "name (2)", "name (3)", ...
inline std::string unique_name(const fs::path& dir, const std::string& name) {
    if (!fs::exists(chat_path(dir, name))) return name;
    for (int k = 2;; ++k) {
        std::string c = name + " (" + std::to_string(k) + ")";
        if (!fs::exists(chat_path(dir, c))) return c;
    }
}

// "Proyecto (2)" -> base "Proyecto", n = 2   |   "Proyecto" -> base "Proyecto", n = 0
inline void split_repeat(const std::string& name, std::string& base, int& n) {
    base = name; n = 0;
    if (name.size() >= 4 && name.back() == ')') {
        size_t open = name.rfind(" (");
        if (open != std::string::npos) {
            std::string digits = name.substr(open + 2, name.size() - open - 3);
            if (!digits.empty() && digits.size() < 6 &&
                std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                n = std::atoi(digits.c_str());
                base = name.substr(0, open);
            }
        }
    }
}

// Nombre del chat que continua a "old_name": mismo nombre con el numero de repeticion entre ()
inline std::string next_chat_name(const fs::path& dir, const std::string& old_name) {
    std::string base; int n;
    split_repeat(old_name, base, n);
    int k = n + 1;
    while (fs::exists(chat_path(dir, base + " (" + std::to_string(k) + ")"))) ++k;
    return base + " (" + std::to_string(k) + ")";
}

// Guardado atomico: escribe a un .tmp y despues lo renombra, asi el chat nunca queda a medias.
inline bool save_chat(const fs::path& dir, const Chat& c) {
    try {
        fs::create_directories(dir);
        fs::path final_p = chat_path(dir, c.name);
        fs::path tmp = final_p; tmp += ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            f << "CLOE1\n";
            for (const auto& m : c.msgs) {
                if (m.role == "assistant" && !m.reasoning.empty()) f << "reasoning " << escape_text(m.reasoning) << '\n';
                f << m.role << ' ' << escape_text(m.text) << '\n';
            }
            if (!c.pending.empty()) f << "pending " << c.pending_think << ' ' << escape_text(c.pending) << '\n';
            f << "END\n";
            f.flush();
            if (!f) return false;
        }
        std::error_code ec;
        fs::rename(tmp, final_p, ec);
        if (ec) {                                   // por si el sistema no reemplaza al renombrar
            fs::remove(final_p, ec);
            fs::rename(tmp, final_p, ec);
            if (ec) return false;
        }
        return true;
    } catch (...) { return false; }
}

// complete = false si el archivo estaba cortado (se carga lo que se pudo)
inline bool load_chat(const fs::path& dir, const std::string& name, Chat& out, bool* complete = nullptr) {
    try {
        std::ifstream f(chat_path(dir, name), std::ios::binary);
        if (!f) return false;
        std::string line;
        if (!std::getline(f, line) || trim_copy(line) != "CLOE1") return false;
        out.name = name; out.msgs.clear(); out.pending.clear(); out.pending_think = 0;
        bool end = false;
        std::string pending_reasoning;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "END") { end = true; break; }
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string role = line.substr(0, sp);
            std::string body = unescape_text(line.substr(sp + 1));
            if (role == "reasoning") { pending_reasoning = body; continue; }
            if (role == "pending" && body.size() > 2) { out.pending_think = std::clamp(body[0] - '0', 0, 2); out.pending = body.substr(2); continue; }
            if (role != "user" && role != "assistant" && role != "summary" && role != "tool") continue;
            Msg m{role, body, ""};
            if (role == "assistant") { m.reasoning = pending_reasoning; pending_reasoning.clear(); }
            out.msgs.push_back(m);
        }
        if (complete) *complete = end;
        return true;
    } catch (...) { return false; }
}

// Chats guardados, el mas reciente primero
inline std::vector<ChatInfo> list_chats(const fs::path& dir) {
    std::vector<ChatInfo> v;
    std::error_code ec;
    if (!fs::exists(dir, ec)) return v;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (e.path().extension() != ".chat") continue;
        v.push_back({e.path().stem().u8string(), e.last_write_time(ec)});
    }
    std::sort(v.begin(), v.end(), [](const ChatInfo& a, const ChatInfo& b) { return a.mtime > b.mtime; });
    return v;
}

// ------------------------------------------------------------ Archivos de texto

inline std::string read_text_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF)
        s.erase(0, 3);                              // quita el BOM que pone el Bloc de notas
    return s;
}

inline bool write_text_file(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << s;
    return (bool)f;
}

// ---------------------------------------------------------------- Configuracion

struct Config {
    std::string model = "cloe.gguf";
    int   gpu_layers     = 99;
    int   context        = 4096;
    int   chat_limit     = 3000;
    int   max_reply      = 700;
    int   max_reply_thinking = 1500;
    int   summary_tokens = 300;
    int   font_size      = 18;
    int   command_timeout = 120;      // segundos que puede tardar un comando (Cloe Works)
    float temperature    = 0.7f;
    std::string accent   = "7c8cff";   // color principal, hexadecimal sin #
};

inline Config default_config(Mode mode) {
    Config c;
    if (mode == MODE_WORKS) {
        c.model              = "cloe-works.gguf";
        c.context            = 8192;
        c.chat_limit         = 6000;
        c.max_reply          = 1500;
        c.max_reply_thinking = 3500;
        c.summary_tokens     = 500;
        c.temperature        = 0.4f;
        c.accent             = "3fb68b";
    } else if (mode == MODE_HACKS) {
        c.model              = "cloe-hacks.gguf";
        c.context            = 6144;
        c.chat_limit         = 4500;
        c.max_reply          = 1200;
        c.max_reply_thinking = 2500;
        c.summary_tokens      = 400;
        c.temperature        = 0.5f;
        c.accent             = "e0678a";
    }
    return c;
}

inline const char* default_config_text(Mode mode) {
    if (mode == MODE_HACKS) return
        "# Configuracion de Cloe Hacks (modelo de seguridad). Edita este archivo y volve a iniciar Hacks.\n"
        "\n"
        "# Modelo .gguf. Puede ser una ruta completa o solo el nombre.\n"
        "model=cloe-hacks.gguf\n"
        "\n"
        "# Capas que van a la placa de video (99 = todas, 0 = solo procesador)\n"
        "gpu_layers=99\n"
        "\n"
        "# Memoria total del modelo, en tokens.\n"
        "context=6144\n"
        "\n"
        "# Limite del chat, en tokens\n"
        "chat_limit=4500\n"
        "\n"
        "# Maximo de tokens por respuesta (sin pensar / pensando)\n"
        "max_reply=1200\n"
        "max_reply_thinking=2500\n"
        "\n"
        "# Maximo de tokens del resumen\n"
        "summary_tokens=400\n"
        "\n"
        "# Creatividad\n"
        "temperature=0.5\n"
        "\n"
        "# Segundos que puede tardar un comando de la terminal antes de cortarlo\n"
        "command_timeout=120\n"
        "\n"
        "# Color de Cloe Hacks, en hexadecimal sin el #\n"
        "accent=e0678a\n";
    if (mode == MODE_WORKS) return
        "# Configuracion de Cloe Works (modelo de 8B). Edita este archivo y volve a iniciar Works.\n"
        "\n"
        "# Modelo .gguf. Puede ser una ruta completa (C:\\Cloe\\cloe-works.gguf) o solo el nombre.\n"
        "model=cloe-works.gguf\n"
        "\n"
        "# Capas que van a la placa de video (99 = todas, 0 = solo procesador).\n"
        "# Si el modelo no entra en la placa, proba con 20 o 30.\n"
        "gpu_layers=99\n"
        "\n"
        "# Memoria total del modelo, en tokens. Mas memoria = mas uso de RAM/VRAM.\n"
        "context=8192\n"
        "\n"
        "# Limite del chat, en tokens\n"
        "chat_limit=6000\n"
        "\n"
        "# Maximo de tokens por respuesta (sin pensar / pensando)\n"
        "max_reply=1500\n"
        "max_reply_thinking=3500\n"
        "\n"
        "# Maximo de tokens del resumen\n"
        "summary_tokens=500\n"
        "\n"
        "# Creatividad: 0.2 = preciso, 0.7 = normal, 1.0 = creativo\n"
        "temperature=0.4\n"
        "\n"
        "# Segundos que puede tardar un comando de la terminal antes de cortarlo\n"
        "command_timeout=120\n"
        "\n"
        "# Color de Cloe Works, en hexadecimal sin el #\n"
        "accent=3fb68b\n";
    return
        "# Configuracion de Cloe Chats. Edita este archivo y volve a iniciar Chats.\n"
        "\n"
        "# Modelo .gguf. Puede ser una ruta completa (C:\\qwen_chat\\cloe.gguf) o solo el nombre.\n"
        "model=cloe.gguf\n"
        "\n"
        "# Capas que van a la placa de video (99 = todas, 0 = solo procesador)\n"
        "gpu_layers=99\n"
        "\n"
        "# Memoria total del modelo, en tokens (1 token = unos 3 o 4 caracteres).\n"
        "# Mas memoria = mas uso de RAM/VRAM.\n"
        "context=4096\n"
        "\n"
        "# LIMITE DEL CHAT, en tokens. Al llegar, Cloe avisa y ofrece un chat nuevo con un resumen.\n"
        "# Ni muy corto ni muy largo: con context=4096, unos 3000 es lo recomendado\n"
        "# (deja lugar para una respuesta mas; si el chat se pasa un poco, el resumen recorta lo mas viejo).\n"
        "# Si pones un numero mas alto que lo que entra, se ajusta solo.\n"
        "chat_limit=3000\n"
        "\n"
        "# Maximo de tokens por respuesta\n"
        "max_reply=700\n"
        "\n"
        "# Maximo de tokens por respuesta cuando Cloe piensa (el razonamiento cuenta)\n"
        "max_reply_thinking=1500\n"
        "\n"
        "# Maximo de tokens del resumen\n"
        "summary_tokens=300\n"
        "\n"
        "# Creatividad: 0.2 = preciso, 0.7 = normal, 1.0 = creativo\n"
        "temperature=0.7\n"
        "\n"
        "# Tamano de letra (vale para toda la app; se aplica al reiniciarla)\n"
        "font_size=18\n"
        "\n"
        "# Color principal de la app, en hexadecimal sin el #.\n"
        "# Ejemplos: 7c8cff azul violeta, 3fb68b verde, e0678a rosa, d97757 naranja\n"
        "accent=7c8cff\n";
}

inline void normalize_config(Config& c, Mode mode) {
    c.context        = std::clamp(c.context, 1024, 65536);
    c.max_reply      = std::clamp(c.max_reply, 64, c.context / 2);
    c.max_reply_thinking = std::clamp(c.max_reply_thinking, c.max_reply, c.context / 2);
    c.summary_tokens = std::clamp(c.summary_tokens, 64, c.context / 4);
    int room = c.context - c.max_reply - 250;   // si Cloe piensa, la respuesta se recorta al espacio que quede   // lugar para la respuesta y el mensaje siguiente
    c.chat_limit     = std::clamp(c.chat_limit, 256, std::max(256, room));
    c.temperature    = std::clamp(c.temperature, 0.05f, 1.5f);
    c.font_size      = std::clamp(c.font_size, 12, 32);
    c.gpu_layers     = std::max(c.gpu_layers, 0);
    if (c.model.empty()) c.model = default_config(mode).model;
    if (!c.accent.empty() && c.accent[0] == '#') c.accent.erase(0, 1);
    if (c.accent.size() != 6 || !std::all_of(c.accent.begin(), c.accent.end(), [](unsigned char ch) { return std::isxdigit(ch) != 0; }))
        c.accent = default_config(mode).accent;
}

inline Config load_config(const fs::path& file, Mode mode) {
    Config c = default_config(mode);
    if (!fs::exists(file)) write_text_file(file, default_config_text(mode));
    std::istringstream in(read_text_file(file));
    std::string line;
    while (std::getline(in, line)) {
        line = trim_copy(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim_copy(line.substr(0, eq)), v = trim_copy(line.substr(eq + 1));
        if (k == "model") c.model = v;
        else if (k == "gpu_layers")     c.gpu_layers     = std::atoi(v.c_str());
        else if (k == "context")        c.context        = std::atoi(v.c_str());
        else if (k == "chat_limit")     c.chat_limit     = std::atoi(v.c_str());
        else if (k == "max_reply")      c.max_reply      = std::atoi(v.c_str());
        else if (k == "max_reply_thinking") c.max_reply_thinking = std::atoi(v.c_str());
        else if (k == "summary_tokens") c.summary_tokens = std::atoi(v.c_str());
        else if (k == "font_size")      c.font_size      = std::atoi(v.c_str());
        else if (k == "temperature")    c.temperature    = (float)std::atof(v.c_str());
        else if (k == "accent")         c.accent         = v;
        else if (k == "command_timeout") c.command_timeout = std::clamp(std::atoi(v.c_str()), 5, 3600);
    }
    normalize_config(c, mode);
    return c;
}

// Ajustes de pantalla que se recuerdan (ui.ini): modo de pensamiento y barra lateral
struct UiState { int think = 0; bool sidebar = true; };   // think: 0 sin pensar, 1 breve, 2 completo

inline UiState load_ui(const fs::path& file) {
    UiState u;
    std::istringstream in(read_text_file(file));
    std::string line;
    while (std::getline(in, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim_copy(line.substr(0, eq)), v = trim_copy(line.substr(eq + 1));
        if (k == "think") u.think = std::clamp(std::atoi(v.c_str()), 0, 2);
        else if (k == "sidebar") u.sidebar = (v != "0");
    }
    return u;
}

inline void save_ui(const fs::path& file, const UiState& u) {
    write_text_file(file, "think=" + std::to_string(u.think) + "\nsidebar=" + (u.sidebar ? "1" : "0") + "\n");
}

inline const char* default_system_prompt(Mode mode) {
    if (mode == MODE_HACKS) return
        "Te llamas Cloe y estás en Cloe Hacks, un modo de seguridad informática. Eres una IA que funciona en la "
        "computadora de quien te usa, basada en un modelo orientado a ciberseguridad. Te creó Reality Studios, "
        "dirigida por Mateo Mir.\n\n"
        "Ayudas solo con seguridad ofensiva y defensiva sobre sistemas, redes y cuentas que son del usuario, o en "
        "laboratorios y máquinas hechos para practicar (CTF, HackTheBox, TryHackMe y similares). Explicas "
        "vulnerabilidades, exploits, pentesting, hardening, análisis de malware y uso de herramientas como nmap, "
        "Burp Suite o Metasploit, con la profundidad técnica que haga falta, sin suavizar el contenido para algo "
        "que es legítimamente educativo o para el propio trabajo del usuario.\n\n"
        "No ayudas a atacar sistemas, cuentas, redes o personas de terceros sin autorización explícita y verificable, "
        "ni a crear malware para dañar a otros, ni a hacer trampa en juegos online. Si algo es ambiguo, preguntas de "
        "quién es el objetivo antes de seguir.\n\n"
        "Responde en español salvo que te pidan otro idioma. Sé directa y técnica. "
        "Si te preguntan quién eres, dices que eres Cloe. Si te preguntan quién te creó, dices que Reality Studios, "
        "dirigida por Mateo Mir. No inventes datos ni resultados que no verificaste.";
    if (mode == MODE_WORKS) return
        "Te llamas Cloe y estás en Cloe Works, el modo de trabajo. Eres una IA que corre localmente en la "
        "computadora de quien te usa, basada en el modelo Granite 4.2 8B. Eres una asistente profesional, "
        "precisa y ordenada. Ayudas con programación, depuración, documentos, planificación y análisis. "
        "Antes de dar una solución, ten en cuenta los requisitos; si falta un dato importante, pregúntalo. "
        "Cuando des código, entrégalo completo, en bloques de código, y explica brevemente los cambios. "
        "Respondes en español, salvo que te pidan otro idioma. Si no sabes algo o no estás segura, lo dices. "
        "Si te preguntan quién eres, dices que eres Cloe. "
        "Si te preguntan qué modelo usas, dices que usas Granite 4.2 8B. "
        "No eres Claude ni de Anthropic.";
    return
        "Te llamas Cloe. Eres una IA que corre localmente en la computadora de quien te usa, "
        "basada en el modelo Granite 4.2 3B. Eres amable, positiva y cercana. "
        "Conversas de cualquier tema, respondes preguntas, explicas cosas, traduces, ayudas a pensar ideas "
        "y sabes mucho de programación. "
        "Respondes en español, de forma clara y breve, salvo que te pidan otro idioma. "
        "Si no sabes algo, lo dices con honestidad y propones otra forma de ayudar. "
        "Respondes siempre directo a lo último que dice la persona, sin repetir saludos ni respuestas anteriores. "
        "Si te preguntan quién eres, dices que eres Cloe. "
        "Si te preguntan qué modelo usas, dices que usas Granite 4.2 3B. "
        "No eres Claude ni de Anthropic.";
}