// tools.h - Herramientas de Cloe Works: carpetas permitidas, archivos y terminal.
// Reglas: los archivos solo dentro de las carpetas que eligio la persona; escribir y ejecutar SIEMPRE se confirman.
// La terminal NO queda encerrada en las carpetas: un comando puede tocar lo mismo que tu usuario.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN         // sin esto windows.h define "small" y rompe Fonts::small
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <cwctype>
#include <map>
#include <thread>
#ifdef _WIN32
#include <wininet.h>
#pragma comment(lib, "wininet.lib")
#endif
#include "chatstore.h"

constexpr size_t MAX_FILE_BYTES = 6000;      // lo que se le muestra al modelo de un archivo
constexpr size_t MAX_OUTPUT_BYTES = 4000;    // lo que se le muestra de la salida de un comando

// auto_run en false (modo manual, el de siempre): escribir archivos y ejecutar comandos piden
// confirmacion antes de cada uno. En true (modo automatico): los hace solo, sin preguntar.
struct Perms { bool terminal = false, internet = false, auto_run = false; std::vector<std::string> folders; };
struct ToolCall { std::string name; std::map<std::string, std::string> args; };

inline Perms load_perms(const fs::path& file) {
    Perms p;
    std::istringstream in(read_text_file(file));
    std::string line;
    while (std::getline(in, line)) {
        line = trim_copy(line);
        if (line == "terminal=1") p.terminal = true;
        else if (line == "internet=1") p.internet = true;
        else if (line == "auto=1") p.auto_run = true;
        else if (line.rfind("carpeta=", 0) == 0 && line.size() > 8) p.folders.push_back(line.substr(8));
    }
    return p;
}
inline bool save_perms(const fs::path& file, const Perms& p) {
    std::string s = std::string("terminal=") + (p.terminal ? "1" : "0") + "\ninternet=" + (p.internet ? "1" : "0") +
                     "\nauto=" + (p.auto_run ? "1" : "0") + "\n";
    for (const auto& f : p.folders) s += "carpeta=" + f + "\n";
    return write_text_file(file, s);
}

// ------------------------------------------------------------ Pedidos del modelo (formato XML de Granite 4.2)
// <tool_call>\n<function=nombre>\n<parameter=x>\nvalor\n</parameter>\n</function>\n</tool_call>
inline std::vector<ToolCall> parse_calls(const std::string& text) {
    std::vector<ToolCall> out;
    size_t pos = 0;
    while ((pos = text.find("<tool_call>", pos)) != std::string::npos) {
        size_t end = text.find("</tool_call>", pos);
        if (end == std::string::npos) break;
        const std::string blk = text.substr(pos, end - pos);
        pos = end + 12;
        size_t f = blk.find("<function=");
        if (f == std::string::npos) continue;
        size_t fe = blk.find('>', f);
        if (fe == std::string::npos) continue;
        ToolCall c;
        c.name = trim_copy(blk.substr(f + 10, fe - f - 10));
        size_t q = fe;
        while ((q = blk.find("<parameter=", q)) != std::string::npos) {
            size_t ne = blk.find('>', q);
            if (ne == std::string::npos) break;
            size_t ve = blk.find("</parameter>", ne);
            if (ve == std::string::npos) break;
            std::string key = trim_copy(blk.substr(q + 11, ne - q - 11));
            std::string val = blk.substr(ne + 1, ve - ne - 1);
            if (!val.empty() && val.front() == '\n') val.erase(0, 1);
            if (!val.empty() && val.back() == '\n') val.pop_back();
            c.args[key] = val;
            q = ve + 12;
        }
        out.push_back(c);
    }
    return out;
}
inline std::string strip_calls(const std::string& text) {
    std::string s = text;
    size_t a;
    while ((a = s.find("<tool_call>")) != std::string::npos) {
        size_t b = s.find("</tool_call>", a);
        s.erase(a, b == std::string::npos ? std::string::npos : b + 12 - a);
    }
    return trim_copy(s);
}
inline bool has_open_call(const std::string& s) {
    size_t a = s.rfind("<tool_call>");
    return a != std::string::npos && s.find("</tool_call>", a) == std::string::npos;
}
inline std::string json_quote(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c < 32) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}
inline std::string args_json(const ToolCall& c) {
    std::string o = "{";
    for (const auto& kv : c.args) o += (o.size() > 1 ? "," : "") + json_quote(kv.first) + ":" + json_quote(kv.second);
    return o + "}";
}
// ------------------------------------------------------------ Fecha y hora reales (el modelo no tiene reloj propio)
inline std::string current_datetime() {
    static const char* dias[] = {"domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"};
    const std::time_t t = std::time(nullptr);
    std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tmv);
    return std::string(dias[tmv.tm_wday]) + " " + buf;
}

// ------------------------------------------------------------ Internet: solo busqueda, de solo lectura
inline std::string url_encode(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
        else { char b[4]; std::snprintf(b, sizeof(b), "%%%02X", c); o += b; }
    }
    return o;
}
inline std::string url_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) {
            o += (char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
            i += 2;
        } else if (s[i] == '+') o += ' ';
        else o += s[i];
    }
    return o;
}
inline std::string utf8_from_codepoint(unsigned cp) {
    std::string o;
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
    else { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    return o;
}
inline std::string decode_entities(std::string s) {
    // entidades con nombre (& primero: si no, "&amp;aacute;" quedaria mal)
    static const std::pair<const char*, const char*> named[] = {
        {"amp;", "&"}, {"quot;", "\""}, {"apos;", "'"}, {"lt;", "<"}, {"gt;", ">"}, {"nbsp;", " "},
        {"aacute;", "á"}, {"eacute;", "é"}, {"iacute;", "í"}, {"oacute;", "ó"}, {"uacute;", "ú"},
        {"Aacute;", "Á"}, {"Eacute;", "É"}, {"Iacute;", "Í"}, {"Oacute;", "Ó"}, {"Uacute;", "Ú"},
        {"ntilde;", "ñ"}, {"Ntilde;", "Ñ"}, {"uuml;", "ü"}, {"Uuml;", "Ü"}, {"iexcl;", "¡"}, {"iquest;", "¿"},
    };
    std::string o;
    for (size_t i = 0; i < s.size();) {
        if (s[i] != '&') { o += s[i++]; continue; }
        if (i + 1 < s.size() && s[i + 1] == '#') {                 // numerica: &#231; o &#xE7;
            const bool hex = i + 2 < s.size() && (s[i + 2] == 'x' || s[i + 2] == 'X');
            const size_t ds = i + (hex ? 3 : 2);
            size_t de = ds;
            while (de < s.size() && (hex ? std::isxdigit((unsigned char)s[de]) : std::isdigit((unsigned char)s[de]))) ++de;
            if (de > ds && de < s.size() && s[de] == ';') {
                const unsigned cp = (unsigned)std::strtoul(s.substr(ds, de - ds).c_str(), nullptr, hex ? 16 : 10);
                o += utf8_from_codepoint(cp);
                i = de + 1;
                continue;
            }
        }
        bool matched = false;
        for (const auto& kv : named) {
            const size_t n = std::strlen(kv.first);
            if (s.compare(i + 1, n, kv.first) == 0) { o += kv.second; i += 1 + n; matched = true; break; }
        }
        if (!matched) o += s[i++];
    }
    return o;
}
inline std::string strip_tags(const std::string& s) {
    std::string o;
    bool in = false;
    for (char c : s) { if (c == '<') in = true; else if (c == '>') in = false; else if (!in) o += c; }
    return decode_entities(trim_copy(o));
}

// Pagina via HTTPS. En Windows usa WinINet (certificados del sistema); en otros sistemas, curl (solo para desarrollo/pruebas).
inline std::string http_get(const std::string& url, int timeout_s, std::string* err) {
#ifdef _WIN32
    HINTERNET hi = InternetOpenA("Cloe/1.0", INTERNET_OPEN_TYPE_PRECONFIG, nullptr, nullptr, 0);
    if (!hi) { *err = "No pude iniciar la conexión a internet."; return ""; }
    const DWORD tm = (DWORD)timeout_s * 1000;
    InternetSetOptionA(hi, INTERNET_OPTION_CONNECT_TIMEOUT, (LPVOID)&tm, sizeof(tm));
    InternetSetOptionA(hi, INTERNET_OPTION_RECEIVE_TIMEOUT, (LPVOID)&tm, sizeof(tm));
    InternetSetOptionA(hi, INTERNET_OPTION_SEND_TIMEOUT, (LPVOID)&tm, sizeof(tm));
    HINTERNET hu = InternetOpenUrlA(hi, url.c_str(), nullptr, 0,
                                     INTERNET_FLAG_SECURE | INTERNET_FLAG_RELOAD | INTERNET_FLAG_NO_CACHE_WRITE | INTERNET_FLAG_NO_UI, 0);
    if (!hu) { InternetCloseHandle(hi); *err = "No pude conectarme al buscador."; return ""; }
    std::string out;
    char buf[4096];
    DWORD n = 0;
    while (InternetReadFile(hu, buf, sizeof(buf), &n) && n > 0) {
        out.append(buf, n);
        if (out.size() > 2 * 1024 * 1024) break;      // tope de seguridad
    }
    InternetCloseHandle(hu);
    InternetCloseHandle(hi);
    return out;
#else
    (void)err;
    const std::string cmd = "curl -sL --max-time " + std::to_string(timeout_s) + " -A \"Mozilla/5.0\" \"" + url + "\"";
    FILE* f = popen(cmd.c_str(), "r");
    if (!f) return "";
    std::string out;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    pclose(f);
    return out;
#endif
}

struct SearchHit { std::string title, url, snippet; };
inline std::vector<SearchHit> parse_search_html(const std::string& html) {
    std::vector<SearchHit> out;
    size_t pos = 0;
    while (out.size() < 6) {
        const size_t a = html.find("result__a", pos);
        if (a == std::string::npos) break;
        const size_t href_s = html.rfind("href=\"", a);
        if (href_s == std::string::npos || href_s < pos) { pos = a + 9; continue; }
        const size_t vs = href_s + 6, href_e = html.find('"', vs);
        if (href_e == std::string::npos) break;
        const std::string href = html.substr(vs, href_e - vs);
        const size_t tag_end = html.find('>', a);
        const size_t text_end = tag_end == std::string::npos ? std::string::npos : html.find("</a>", tag_end);
        if (tag_end == std::string::npos || text_end == std::string::npos) break;
        const std::string title = strip_tags(html.substr(tag_end + 1, text_end - tag_end - 1));
        std::string link = href;
        const size_t uddg = href.find("uddg=");
        if (uddg != std::string::npos) {
            const size_t us = uddg + 5, ue = href.find('&', us);
            link = url_decode(href.substr(us, ue == std::string::npos ? std::string::npos : ue - us));
        } else if (link.rfind("//", 0) == 0) link = "https:" + link;
        std::string snippet;
        const size_t sp = html.find("result__snippet", text_end);
        if (sp != std::string::npos) {
            const size_t sp_tag_end = html.find('>', sp);
            const size_t sp_end = sp_tag_end == std::string::npos ? std::string::npos : html.find("</a>", sp_tag_end);
            if (sp_end != std::string::npos) snippet = strip_tags(html.substr(sp_tag_end + 1, sp_end - sp_tag_end - 1));
        }
        if (!title.empty() && !link.empty()) out.push_back({title, link, snippet});
        pos = text_end + 4;
    }
    return out;
}

inline std::string web_search(const std::string& query, int timeout_s) {
    if (trim_copy(query).empty()) return "Falta la consulta.";
    std::string err;
    const std::string html = http_get("https://html.duckduckgo.com/html/?q=" + url_encode(query), timeout_s, &err);
    if (html.empty()) return err.empty() ? "No hubo respuesta del buscador (revisá la conexión a internet)." : err;
    const auto hits = parse_search_html(html);
    if (hits.empty()) return "No encontré resultados para: " + query;
    std::string out = "Resultados para \"" + query + "\":\n\n";
    int i = 1;
    for (const auto& r : hits) {
        out += std::to_string(i++) + ". " + r.title + "\n   " + r.url + "\n";
        if (!r.snippet.empty()) out += "   " + r.snippet + "\n";
        out += "\n";
    }
    return out;
}

inline std::string arg(const ToolCall& c, const char* k) { auto i = c.args.find(k); return i == c.args.end() ? "" : i->second; }

// ------------------------------------------------------------ Texto
inline bool valid_utf8(const std::string& s, std::string* fixed = nullptr) {
    bool ok = true;
    std::string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t n = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >> 4) == 14 ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        bool good = n > 0 && i + n <= s.size();
        for (size_t k = 1; good && k < n; ++k) good = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (good && c != 0) { o.append(s, i, n); i += n; }
        else { ok = false; o += '?'; ++i; }
    }
    if (fixed) *fixed = o;
    return ok;
}

// ------------------------------------------------------------ Carpetas permitidas
inline std::vector<fs::path::string_type> path_parts(const fs::path& p) {
    std::vector<fs::path::string_type> v;
    for (const auto& part : fs::weakly_canonical(p)) {
        auto s = part.native();
#ifdef _WIN32
        for (auto& ch : s) ch = (wchar_t)std::towlower(ch);
#endif
        if (!s.empty()) v.push_back(s);
    }
    return v;
}
inline bool is_inside(const fs::path& p, const fs::path& root) {
    auto a = path_parts(p), b = path_parts(root);
    return !b.empty() && a.size() >= b.size() && std::equal(b.begin(), b.end(), a.begin());
}
// Convierte lo que pidio el modelo en una ruta real, o explica por que no se puede
inline bool resolve_allowed(const Perms& perms, const fs::path& private_dir, const std::string& wanted, fs::path& out, std::string& err) {
    if (perms.folders.empty()) { err = "No hay carpetas permitidas. La persona las agrega en el botón Permisos."; return false; }
    try {
        fs::path p = fs::u8path(wanted.empty() ? "." : wanted);
        if (p.is_relative()) p = fs::u8path(perms.folders.front()) / p;
        p = fs::weakly_canonical(p);
        if (is_inside(p, private_dir)) { err = "Esa carpeta es de la configuración de Cloe y no se puede tocar."; return false; }
        for (const auto& f : perms.folders)
            if (is_inside(p, fs::u8path(f))) { out = p; return true; }
        err = "Ruta fuera de las carpetas permitidas: " + p.u8string();
    } catch (const std::exception&) { err = "Ruta no válida: " + wanted; }
    return false;
}

// ------------------------------------------------------------ Buscar texto dentro de archivos (recursivo, de solo lectura)
inline std::string search_files(const fs::path& root, const std::string& needle, size_t& matches) {
    std::string out;
    std::error_code ec;
    fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code fec;
        if (!it->is_regular_file(fec)) continue;
        if (fs::file_size(it->path(), fec) > MAX_FILE_BYTES * 4) continue;    // se salta archivos grandes
        std::ifstream f(it->path(), std::ios::binary);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (content.find('\0') != std::string::npos) continue;               // binario, se lo salta
        std::istringstream lines(content);
        std::string line; int ln = 0;
        while (std::getline(lines, line)) {
            ++ln;
            if (line.find(needle) == std::string::npos) continue;
            ++matches;
            std::string clean; valid_utf8(line, &clean);
            out += it->path().u8string() + ":" + std::to_string(ln) + ": " + utf8_cut(trim_copy(clean), 200) + "\n";
            if (out.size() > MAX_OUTPUT_BYTES) { out += "... (hay más coincidencias, se corta acá)\n"; return out; }
        }
    }
    return out;
}

// ------------------------------------------------------------ Arbol de una carpeta (recursivo, de solo lectura)
inline void tree_rec(const fs::path& dir, std::string& out, int depth, int max_depth) {
    if (depth > max_depth || out.size() > MAX_OUTPUT_BYTES) return;
    std::error_code ec;
    std::vector<fs::directory_entry> entries;
    for (auto& e : fs::directory_iterator(dir, ec)) entries.push_back(e);
    std::sort(entries.begin(), entries.end(), [](const fs::directory_entry& a, const fs::directory_entry& b) {
        return a.path().filename() < b.path().filename();
    });
    for (auto& e : entries) {
        if (out.size() > MAX_OUTPUT_BYTES) { out += std::string(depth * 2, ' ') + "...\n"; return; }
        std::error_code eec;
        out += std::string(depth * 2, ' ') + e.path().filename().u8string() + (e.is_directory(eec) ? "/" : "") + "\n";
        if (e.is_directory(eec)) tree_rec(e.path(), out, depth + 1, max_depth);
    }
}
inline std::string folder_tree(const fs::path& root, int max_depth = 4) {
    std::string out = root.u8string() + "/\n";
    tree_rec(root, out, 1, max_depth);
    return out;
}

// ------------------------------------------------------------ Info basica del sistema (de solo lectura)
inline std::string system_info() {
    std::string out;
#ifdef _WIN32
    MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms))
        out += "RAM: " + std::to_string(ms.ullAvailPhys / (1024ull * 1024)) + " MB libres de " +
               std::to_string(ms.ullTotalPhys / (1024ull * 1024)) + " MB (" + std::to_string(ms.dwMemoryLoad) + "% en uso)\n";
    ULARGE_INTEGER free_bytes{}, total_bytes{};
    if (GetDiskFreeSpaceExW(L"C:\\", &free_bytes, &total_bytes, nullptr))
        out += "Disco C: " + std::to_string(free_bytes.QuadPart / (1024ull * 1024 * 1024)) + " GB libres de " +
               std::to_string(total_bytes.QuadPart / (1024ull * 1024 * 1024)) + " GB\n";
#else
    out += "(la info del sistema solo está implementada para Windows)\n";
#endif
    return out.empty() ? "No pude leer la información del sistema." : out;
}

// ------------------------------------------------------------ Terminal
inline std::string run_command(const std::string& cmd, const fs::path& cwd, int timeout_s, const std::atomic<bool>& cancel) {
    std::string out;
    bool cut = false, timed_out = false, cancelled = false;
    long code = -1;
    const auto t0 = std::chrono::steady_clock::now();
    auto expired = [&] { return std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s); };
    auto keep = [&](const char* b, size_t n) {                    // se guarda el final, que es donde salen los errores
        out.append(b, n);
        if (out.size() > MAX_OUTPUT_BYTES * 2) { out.erase(0, out.size() - MAX_OUTPUT_BYTES); cut = true; }
    };
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return "No pude abrir la terminal.";
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ, &sa, OPEN_EXISTING, 0, nullptr);
    wchar_t sys[MAX_PATH];
    GetSystemDirectoryW(sys, MAX_PATH);
    const std::wstring exe = std::wstring(sys) + L"\\cmd.exe";
    std::wstring line = L"\"" + exe + L"\" /d /s /c \"chcp 65001>nul & " + fs::u8path(cmd).wstring() + L"\"";
    STARTUPINFOW si{}; si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = nul; si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    HANDLE job = CreateJobObjectW(nullptr, nullptr);              // al cerrarlo se cierran tambien los procesos hijos
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li));
    BOOL ok = CreateProcessW(exe.c_str(), &line[0], nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED,
                             nullptr, cwd.wstring().c_str(), &si, &pi);
    CloseHandle(wr); CloseHandle(nul);
    if (!ok) { CloseHandle(rd); CloseHandle(job); return "No pude ejecutar el comando."; }
    AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    for (;;) {
        DWORD avail = 0, got = 0; char buf[2048];
        const bool exited = WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0;
        if (PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            if (ReadFile(rd, buf, std::min<DWORD>(avail, sizeof(buf)), &got, nullptr) && got) keep(buf, got);
        } else if (exited) break;
        else Sleep(20);
        if (cancel) { cancelled = true; break; }
        if (expired()) { timed_out = true; break; }
    }
    DWORD ec = 0;
    if (GetExitCodeProcess(pi.hProcess, &ec)) code = (long)ec;
    CloseHandle(job); CloseHandle(rd); CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
#else
    int fd[2];
    if (pipe(fd)) return "No pude abrir la terminal.";
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        if (chdir(cwd.c_str())) _exit(127);
        dup2(fd[1], 1); dup2(fd[1], 2); close(fd[0]); close(fd[1]); close(0);
        execl("/bin/sh", "sh", "-c", cmd.c_str(), (char*)nullptr);
        _exit(127);
    }
    close(fd[1]);
    for (;;) {
        pollfd pf{fd[0], POLLIN, 0};
        if (poll(&pf, 1, 20) > 0) {
            char buf[2048];
            ssize_t n = read(fd[0], buf, sizeof(buf));
            if (n <= 0) break;
            keep(buf, (size_t)n);
        }
        if (cancel) { cancelled = true; break; }
        if (expired()) { timed_out = true; break; }
    }
    if (cancelled || timed_out) kill(-pid, SIGKILL);
    int st = 0;
    waitpid(pid, &st, 0);
    if (WIFEXITED(st)) code = WEXITSTATUS(st);
    close(fd[0]);
#endif
    if (out.size() > MAX_OUTPUT_BYTES) {
        size_t s = out.size() - MAX_OUTPUT_BYTES;
        while (s < out.size() && ((unsigned char)out[s] & 0xC0) == 0x80) ++s;
        out.erase(0, s); cut = true;
    }
    std::string clean;
    valid_utf8(out, &clean);
    std::string head = cancelled ? "La persona detuvo el comando." : timed_out ? "El comando tardó demasiado y se cortó."
                       : "Código de salida: " + std::to_string(code);
    return head + "\n" + (cut ? "[salida recortada: se muestra el final]\n" : "") + (clean.empty() ? "(sin salida)" : clean);
}

// ------------------------------------------------------------ Ejecutar un pedido
// Leer y listar no cambian nada: no hace falta confirmar. Todo lo que escribe, mueve o borra, si.
inline bool needs_approval(const ToolCall& c) {
    return c.name == "escribir_archivo" || c.name == "ejecutar_comando" ||
           c.name == "mover_archivo" || c.name == "borrar_archivo" || c.name == "agregar_a_archivo";
}

inline std::string run_tool(const ToolCall& c, const Perms& perms, const fs::path& private_dir, int timeout_s, const std::atomic<bool>& cancel) {
    try {
        fs::path p;
        std::string err;
        if (c.name == "listar_carpeta") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            std::vector<std::string> names;
            for (const auto& e : fs::directory_iterator(p)) names.push_back(e.path().filename().u8string() + (e.is_directory() ? "/" : ""));
            std::sort(names.begin(), names.end());
            std::string o = p.u8string() + ":\n";
            for (size_t i = 0; i < names.size(); ++i) {
                if (o.size() > MAX_OUTPUT_BYTES) return o + "... (" + std::to_string(names.size() - i) + " más)";
                o += names[i] + "\n";
            }
            return o;
        }
        if (c.name == "leer_archivo") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            if (!fs::is_regular_file(p)) return "No existe el archivo: " + p.u8string();
            std::ifstream f(p, std::ios::binary);
            std::string s(MAX_FILE_BYTES + 1, '\0');
            f.read(&s[0], (std::streamsize)s.size());
            s.resize((size_t)f.gcount());
            if (s.find('\0') != std::string::npos) return "Es un archivo binario, no se puede leer como texto.";
            const bool cut = s.size() > MAX_FILE_BYTES;
            if (cut) s = utf8_cut(s, MAX_FILE_BYTES);
            std::string clean;
            valid_utf8(s, &clean);
            return clean + (cut ? "\n[ARCHIVO RECORTADO: es más largo. No lo reescribas entero.]" : "");
        }
        if (c.name == "escribir_archivo") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            if (!c.args.count("contenido")) return "Falta el contenido.";
            if (fs::is_symlink(p)) return "No escribo sobre accesos directos simbólicos.";
            if (fs::exists(p)) {
                if (!fs::is_regular_file(p)) return "Esa ruta no es un archivo.";
                if (fs::file_size(p) > MAX_FILE_BYTES) return "No lo reemplazo: es demasiado largo para haberlo leído entero. Escribí un archivo nuevo.";
                if (!valid_utf8(read_text_file(p))) return "No lo reemplazo: no es texto UTF-8 y se dañaría.";
            }
            fs::create_directories(p.parent_path());
            if (!write_text_file(p, arg(c, "contenido"))) return "No pude escribir: " + p.u8string();
            return "Archivo guardado: " + p.u8string();
        }
        if (c.name == "arbol_carpeta") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            return folder_tree(p);
        }
        if (c.name == "buscar_en_archivos") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            const std::string needle = arg(c, "texto");
            if (needle.empty()) return "Falta el texto a buscar.";
            size_t matches = 0;
            const std::string o = search_files(p, needle, matches);
            if (matches == 0) return "No encontré \"" + needle + "\" en " + p.u8string();
            return o;
        }
        if (c.name == "mover_archivo") {
            fs::path from, to; std::string e1, e2;
            if (!resolve_allowed(perms, private_dir, arg(c, "origen"), from, e1)) return e1;
            if (!resolve_allowed(perms, private_dir, arg(c, "destino"), to, e2)) return e2;
            if (!fs::exists(from)) return "No existe: " + from.u8string();
            if (fs::exists(to)) return "Ya hay algo en el destino: " + to.u8string();
            std::error_code ec;
            fs::create_directories(to.parent_path(), ec);
            fs::rename(from, to, ec);
            if (ec) return "No pude mover/renombrar: " + ec.message();
            return "Movido: " + from.u8string() + " -> " + to.u8string();
        }
        if (c.name == "borrar_archivo") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            if (!fs::exists(p)) return "No existe: " + p.u8string();
            if (!fs::is_regular_file(p)) return "Solo puedo borrar archivos, no carpetas: " + p.u8string();
            std::error_code ec;
            fs::remove(p, ec);
            if (ec) return "No pude borrar: " + ec.message();
            return "Borrado: " + p.u8string();
        }
        if (c.name == "agregar_a_archivo") {
            if (!resolve_allowed(perms, private_dir, arg(c, "ruta"), p, err)) return err;
            if (!c.args.count("contenido")) return "Falta el contenido.";
            if (fs::exists(p)) {
                if (!fs::is_regular_file(p)) return "Esa ruta no es un archivo.";
                if (fs::file_size(p) > MAX_FILE_BYTES * 4) return "El archivo ya es muy grande para seguir agregándole con esta herramienta.";
            }
            fs::create_directories(p.parent_path());
            std::ofstream of(p, std::ios::binary | std::ios::app);
            if (!of) return "No pude abrir: " + p.u8string();
            of << arg(c, "contenido");
            of.close();
            return "Agregado al final de: " + p.u8string();
        }
        if (c.name == "info_sistema") return system_info();
        if (c.name == "buscar_en_internet") {
            if (!perms.internet) return "La búsqueda en internet está desactivada. La persona la activa en el botón Permisos.";
            return web_search(arg(c, "consulta"), std::min(timeout_s, 30));
        }
        if (c.name == "ejecutar_comando") {
            if (!perms.terminal) return "La terminal está desactivada. La persona la activa en el botón Permisos.";
            if (!resolve_allowed(perms, private_dir, arg(c, "carpeta"), p, err)) return err;
            const std::string cmd = trim_copy(arg(c, "comando"));
            if (cmd.empty()) return "Falta el comando.";
            for (unsigned char ch : cmd) if (ch < 32) return "Mandá un solo comando en una línea (podés unir con &&).";
            return run_command(cmd, p, timeout_s, cancel);
        }
        return "No existe la herramienta: " + c.name;
    } catch (const std::exception& ex) {
        std::string clean;
        valid_utf8(ex.what(), &clean);
        return "Error: " + clean;
    }
}

// Corre una herramienta en un hilo aparte para que la ventana no se congele
struct ToolRunner {
    std::thread th;
    std::atomic<int> state{0};            // 0 libre, 1 trabajando, 2 terminado
    std::atomic<bool> cancel{false};
    std::string result;
    bool busy() const { return state != 0; }
    void start(ToolCall c, Perms p, fs::path priv, int timeout_s) {
        if (th.joinable()) th.join();
        cancel = false; state = 1;
        th = std::thread([this, c, p, priv, timeout_s] { result = run_tool(c, p, priv, timeout_s, cancel); state = 2; });
    }
    std::string take() { if (th.joinable()) th.join(); state = 0; return result; }
    ~ToolRunner() { cancel = true; if (th.joinable()) th.join(); }
};