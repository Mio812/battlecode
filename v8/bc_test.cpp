// checks bc_forward against PyTorch: reads bc_ref_in.txt (grid codes / scalars per case), prints the 7 outputs
#include <cstdio>
#include <fstream>
#include <iostream>
#include "bc_net.hpp"
int main() {
    std::ifstream in("bc_ref_in.txt");
    uint8_t g[BC_C * 49];
    float s[BC_S];
    while (true) {
        for (int i = 0; i < BC_C * 49; i++) { int v; if (!(in >> v)) return 0; g[i] = (uint8_t)v; }
        for (int i = 0; i < BC_S; i++) in >> s[i];
        BcOut o = bc_forward(g, s);
        for (int a = 0; a < 6; a++) std::printf("%.6f ", o.act[a]);
        std::printf("%.6f\n", o.spr);
    }
}
