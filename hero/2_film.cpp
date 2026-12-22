// scene.cpp - films the word "rahul" as textured 3D letters on a textured floor.
// The video is the only thing MonoCarta gets: no depth, no poses.
// g++ -O3 -march=native -ffast-math -fopenmp scene.cpp -o scene && ./scene <frames> <step>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct V { float x, y, z; };
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
static float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V norm(V a) { return a * (1.f / sqrtf(dot(a, a))); }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static const int W = 960, H = 540, S = 3;
static const float FX = 640, HALF = .55f, WIDE = 10.f;
static int sw, sh; static float unit; static std::vector<float> sd;
static float glyph(float x, float y) {  // signed distance to the word, y up from the floor
    float u = x / unit + sw * .5f, v = sh - 40 - y / unit;
    float cu = std::clamp(u, 0.f, sw - 1.01f), cv = std::clamp(v, 0.f, sh - 1.01f);
    int i = cu, j = cv; float a = cu - i, b = cv - j;
    float d = (sd[j*sw+i]*(1-a)+sd[j*sw+i+1]*a)*(1-b)+(sd[(j+1)*sw+i]*(1-a)+sd[(j+1)*sw+i+1]*a)*b;
    return (d + hypotf(u - cu, v - cv)) * unit;
}
static float word(V p) {
    float d = glyph(p.x, p.y), z = fabsf(p.z) - HALF;
    float o = hypotf(std::max(d, 0.f), std::max(z, 0.f));
    return (o > 0 ? o : std::max(d, z)) - .02f;
}
static float rnd(int x, int y, int z, int s) {
    uint32_t h = x * 374761393u + y * 668265263u + z * 2147483647u + s * 1274126177u;
    h = (h ^ h >> 13) * 1274126177u; h ^= h >> 16; h *= 2246822519u; h ^= h >> 13; return (h & 0xffffff) / 16777216.f;
}
static float cells(V p, float size, int s) {
    return rnd((int)floorf(p.x / size + .37f), (int)floorf(p.y / size + .21f), (int)floorf(p.z / size + .43f), s);
}
int main(int c, char** v) {
    FILE* f = fopen("sdf.txt", "r"); if (fscanf(f, "%d %d", &sw, &sh) != 2) return 1; fclose(f);
    sd.resize(sw * sh); f = fopen("sdf.raw", "rb"); if (fread(sd.data(), 4, sd.size(), f) != sd.size()) return 1; fclose(f);
    unit = WIDE / (sw - 80);
    int n = atoi(v[1]), step = atoi(v[2]);
    V L = norm({.45f, .8f, .65f});
    std::vector<uint8_t> img(W * H * 3);
    for (int k = 0; k < n; k += step) {
        float t = k / (n - 1.f), a = (-48 + 96 * t) * M_PI / 180;
        float R = 8.6f - 1.0f * sinf(t * M_PI), h = 2.2f + 1.3f * sinf(t * 2 * M_PI + .6f);
        V eye = {sinf(a) * R, h, cosf(a) * R}, w = norm(V{sinf(a) * .8f, 1.25f, 0} - eye), u = norm(cross(w, {0, 1, 0})), up = cross(u, w);
        #pragma omp parallel for schedule(dynamic, 4)
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            V sum = {0, 0, 0};
            for (int s = 0; s < S * S; ++s) {
                V d = norm(w + u * ((x - .5f * (W - 1) + (s % S + .5f) / S - .5f) / FX) - up * ((y - .5f * (H - 1) + (s / S + .5f) / S - .5f) / FX));
                float tf = d.y < -1e-4f ? -eye.y / d.y : 1e9f, q = 3, dist = 1;
                for (int i = 0; i < 90 && q < 22 && dist > .002f; ++i) { dist = word(eye + d * q); q += dist; }
                V col = {.05f, .06f, .08f};
                if (dist < .01f && q < tf) {
                    V p = eye + d * q; const float e = .01f;
                    V nn = norm({word(p + V{e,0,0}) - word(p - V{e,0,0}), word(p + V{0,e,0}) - word(p - V{0,e,0}), word(p + V{0,0,e}) - word(p - V{0,0,e})});
                    V m = p - nn * .03f;
                    float g = .42f + .30f * cells(m, .17f, 1) + .28f * cells(m, .071f, 2), pick = cells(m, .26f, 3);
                    V base = pick < .13f ? V{1.f, .50f, .16f} : pick < .27f ? V{.22f, .50f, .85f} : V{.95f, .96f, 1.f};
                    col = base * (g * (.62f + .38f * std::max(dot(nn, L), 0.f)));
                } else if (tf < 60) {
                    V p = eye + d * tf; float r = hypotf(p.x, p.z);
                    float g = .06f + .16f * cells(p, .31f, 4) + .16f * cells(p, .13f, 5);
                    g *= std::clamp(1.6f - r / 11, .25f, 1.f);
                    col = V{.75f, .9f, 1.15f} * g;
                }
                sum = sum + col;
            }
            sum = sum * (1.f / (S * S)); uint8_t* o = &img[(y * W + x) * 3];
            o[0] = std::min(powf(sum.x, 1 / 2.2f), 1.f) * 255; o[1] = std::min(powf(sum.y, 1 / 2.2f), 1.f) * 255; o[2] = std::min(powf(sum.z, 1 / 2.2f), 1.f) * 255;
        }
        fwrite(img.data(), 1, img.size(), stdout);
    }
}
