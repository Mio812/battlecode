// The behaviour-cloning policy (learned from the ladder's top teams' decisions, bc_train.py) - forward pass.
// Input layout and encoding mirror bc_data.features exactly: 20 channels x 7x7 window (row-major from the window's
// top-left) as uint8 codes divided by BC_SCALE, plus 32 scalars. Checked against PyTorch with bc_ref.npz.
#pragma once
#include <algorithm>
#include <cstdint>

#include "bc_weights.hpp"

struct BcOut {
    float act[6];   // first step N/E/S/W, split, suicide/none
    float spr;      // sprint (for moves)
};

// grid: [BC_C][49] uint8 codes; scal: [BC_S]
static inline BcOut bc_forward(const uint8_t* grid, const float* scal) {
    static float x0[BC_C * 49], x1[BC_H1 * 49], x2[BC_H2 * 49], h[BC_FC];
    for (int c = 0; c < BC_C; c++)
        for (int i = 0; i < 49; i++) x0[c * 49 + i] = grid[c * 49 + i] / BC_SCALE[c];
    // conv1 3x3, padding 1
    for (int o = 0; o < BC_H1; o++)
        for (int y = 0; y < 7; y++)
            for (int x = 0; x < 7; x++) {
                float acc = BC_C1_B[o];
                for (int c = 0; c < BC_C; c++) {
                    const float* w = BC_C1_W + ((o * BC_C + c) * 9);
                    const float* in = x0 + c * 49;
                    for (int ky = 0; ky < 3; ky++) {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy > 6) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int xx = x + kx - 1;
                            if (xx < 0 || xx > 6) continue;
                            acc += w[ky * 3 + kx] * in[yy * 7 + xx];
                        }
                    }
                }
                x1[o * 49 + y * 7 + x] = acc > 0 ? acc : 0;
            }
    // conv2
    for (int o = 0; o < BC_H2; o++)
        for (int y = 0; y < 7; y++)
            for (int x = 0; x < 7; x++) {
                float acc = BC_C2_B[o];
                for (int c = 0; c < BC_H1; c++) {
                    const float* w = BC_C2_W + ((o * BC_H1 + c) * 9);
                    const float* in = x1 + c * 49;
                    for (int ky = 0; ky < 3; ky++) {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy > 6) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int xx = x + kx - 1;
                            if (xx < 0 || xx > 6) continue;
                            acc += w[ky * 3 + kx] * in[yy * 7 + xx];
                        }
                    }
                }
                x2[o * 49 + y * 7 + x] = acc > 0 ? acc : 0;
            }
    // fc over [conv2 flattened (C,H,W), scalars]
    const int IN = BC_H2 * 49 + BC_S;
    for (int j = 0; j < BC_FC; j++) {
        const float* w = BC_FC_W + j * IN;
        float acc = BC_FC_B[j];
        for (int k = 0; k < BC_H2 * 49; k++) acc += w[k] * x2[k];
        for (int k = 0; k < BC_S; k++) acc += w[BC_H2 * 49 + k] * scal[k];
        h[j] = acc > 0 ? acc : 0;
    }
    BcOut out;
    for (int a = 0; a < 6; a++) {
        float acc = BC_ACT_B[a];
        for (int j = 0; j < BC_FC; j++) acc += BC_ACT_W[a * BC_FC + j] * h[j];
        out.act[a] = acc;
    }
    float acc = BC_SPR_B[0];
    for (int j = 0; j < BC_FC; j++) acc += BC_SPR_W[j] * h[j];
    out.spr = acc;
    return out;
}
