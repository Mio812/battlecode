#include "helper.hpp"
#include <fstream>
#include <unistd.h>
#include <dirent.h>
using namespace unswbc;
static std::string listdir(const char* p) {
    std::string out;
    DIR* d = opendir(p);
    if (!d) return std::string("(cannot open ") + p + ")";
    while (auto* e = readdir(d)) { out += e->d_name; out += ","; }
    closedir(d);
    return out;
}
int main(int argc, char** argv) {
    unswbc::init();
    bool first = true;
    while (unswbc::update(*ct, *game)) {
        if (first) {
            first = false;
            char buf[512] = {0};
            const char* cwd = getcwd(buf, sizeof buf);
            ct->output_log("ARGV0", argc > 0 && argv[0] ? argv[0] : "(none)", "CWD", cwd ? cwd : "(null)");
            ct->output_log("LS.", listdir("."));
            ct->output_log("LS/", listdir("/"));
            ct->output_log("LSbot", listdir("/bot"));
            const char* tries[] = {"params.txt", "/bot/params.txt", "./params.txt", "mapdb/trophy.txt", "/bot/mapdb/trophy.txt"};
            for (auto t : tries) { std::ifstream in(t); ct->output_log("OPEN", t, in.good() ? "ok" : "fail"); }
        }
        ct->make_move(ct->get_dir());
        unswbc::end_turn();
    }
}
