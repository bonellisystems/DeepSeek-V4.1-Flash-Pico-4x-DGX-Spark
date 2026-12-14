// dsw_tile_test: dsw_convert's CPU tiling (layout.h's retile, used when there is no GPU) gives the same
// bytes as its GPU tiling (dsk::tile_fp8 / dsk::tile_fp4, called the way GpuTiler calls them), for every
// tensor shape the converter tiles. Host only, so it runs on any machine: the kernels are run serially
// from their index arithmetic (kernels/gemv_fp8.cu k_tile_fp8, kernels/moe.cu k_tile_fp4: which source
// bytes each GPU thread moves where). On a Spark, dsw_kcheck compares layout.h with the compiled kernels
// themselves on a real rank file.
//
//   dsw_tile_test                          the tiled shapes of DeepSeek-V4.1-Flash's plan, every rank
//   dsw_tile_test --ckpt DIR [--world 4]   the tiled shapes make_plan gives DIR's checkpoint, every rank
//                                          (reads the shard headers only)
//   dsw_tile_test --list --ckpt DIR        print those shapes as this file's table
//
// Each shape gets random bytes; un-tiling the result (dsw_verify's direction) must give them back.
// Some random small geometries (stacks included) are checked as well. Exit 0 when every check passes.
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "common/check.h"
#include "weights/layout.h"
#include "weights/plan.h"
#include "weights/safetensors.h"

using namespace dsw;

namespace {

struct Shape {
  Layout layout;
  DType dtype;
  std::vector<uint64_t> shape;
  bool operator<(const Shape& o) const {
    return std::tie(layout, dtype, shape) < std::tie(o.layout, o.dtype, o.shape);
  }
};

// The tiled tensors of DeepSeek-V4.1-Flash's plan (1017 and 1214 alike), all four ranks of four:
// dsw_tile_test --list --ckpt DIR.
const std::vector<Shape> kFlashShapes = {
    {Layout::L1, DType::F8_E4M3, {128, 5120}},
    {Layout::L1, DType::F8_E4M3, {320, 5120}},
    {Layout::L1, DType::F8_E4M3, {576, 5120}},
    {Layout::L1, DType::F8_E4M3, {1280, 15360}},
    {Layout::L1, DType::F8_E4M3, {2048, 4096}},
    {Layout::L1, DType::F8_E4M3, {4096, 1280}},
    {Layout::L1, DType::F8_E4M3, {5120, 576}},
    {Layout::L1, DType::F8_E4M3, {5120, 2048}},
    {Layout::L1, DType::F8_E4M3, {8192, 1280}},
    {Layout::L2, DType::BF16, {32, 5120}},
    {Layout::L2, DType::BF16, {96, 5120}},
    {Layout::L2, DType::BF16, {32320, 256}},
    {Layout::L2, DType::BF16, {32320, 5120}},
    {Layout::L3, DType::F8_E8M0, {128, 576, 160}},
    {Layout::L3, DType::F8_E8M0, {128, 5120, 18}},
    {Layout::L3, DType::F8_E8M0, {384, 576, 160}},
    {Layout::L3, DType::F8_E8M0, {384, 5120, 18}},
    {Layout::L3, DType::E2M1X2, {128, 576, 2560}},
    {Layout::L3, DType::E2M1X2, {128, 5120, 288}},
    {Layout::L3, DType::E2M1X2, {384, 576, 2560}},
    {Layout::L3, DType::E2M1X2, {384, 5120, 288}},
};

// k_tile_fp8, one GPU thread at a time: thread i of N*K/16 moves the source's 16-byte chunk i (chunk c of
// row r) to the 16 bytes at ((r/8)*(K/64) + c/4)*512 + (r%8)*64 + (c%4)*16.
void gpu_tile_fp8(const uint8_t* src, uint8_t* dst, uint64_t N, uint64_t K) {
  const uint64_t chunks = K / 16, P = K / 64;
  for (uint64_t i = 0; i < N * chunks; i++) {
    const uint64_t r = i / chunks, c = i % chunks;
    std::memcpy(dst + ((r / 8) * P + c / 4) * 512 + (r % 8) * 64 + (c % 4) * 16, src + 16 * i, 16);
  }
}

// k_tile_fp4, one GPU thread at a time: thread i of (N/16)*(K/64)*32 is lane i%32 (g = lane/4,
// t = lane%4) of tile p = (i/32) % P of row group n16 = i/32/P. For j = 0..3, with row
// r = 16*n16 + g + 8*(j/2) and 32-element block b = 2p + j%2, it writes the values' 4 bytes at 16b + 4t
// of row r to 16i + 4j, and lanes with t == 0 write the scale byte [r][b] to 4*((n16*P + p)*8 + g) + j.
// GpuTiler tiles values and scales in separate calls and keeps one half of each; so does this (w or s
// may be null).
void gpu_tile_fp4(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st, uint64_t N, uint64_t K) {
  const uint64_t P = K / 64, KB = K / 32;
  for (uint64_t i = 0; i < N / 16 * P * 32; i++) {
    const uint64_t lane = i % 32, g = lane / 4, t = lane % 4, p = i / 32 % P, n16 = i / 32 / P;
    for (uint64_t j = 0; j < 4; j++) {
      const uint64_t r = 16 * n16 + g + 8 * (j / 2), b = 2 * p + j % 2;
      if (w) std::memcpy(wt + 16 * i + 4 * j, w + r * (K / 2) + 16 * b + 4 * t, 4);
      if (s && t == 0) st[4 * ((n16 * P + p) * 8 + g) + j] = s[r * KB + b];
    }
  }
}

int fails = 0, passes = 0;

// Tiles `nat` the two ways and compares; then un-tiles. Returns false on a mismatch.
bool check(const Shape& s, std::mt19937_64& rng, bool quiet) {
  TileGeom g;
  std::string why, what = std::string(layout_name(s.layout)) + " " + dtype_name(s.dtype) + " [";
  for (size_t i = 0; i < s.shape.size(); i++) what += (i ? "," : "") + std::to_string(s.shape[i]);
  what += "]";
  if (!tile_geom(s.layout, s.dtype, uint32_t(s.shape.size()), s.shape.data(), g, &why)) {
    std::printf("FAIL %s: %s\n", what.c_str(), why.c_str());
    return ++fails, false;
  }
  uint64_t bytes = dtype_bytes(s.dtype);
  for (uint64_t d : s.shape) bytes *= d;
  std::vector<uint8_t> nat(bytes), gpu(bytes, 0), cpu(bytes, 0), back(bytes, 0);
  for (uint64_t i = 0; i < bytes; i += 8) {
    const uint64_t v = rng();
    std::memcpy(nat.data() + i, &v, std::min<uint64_t>(8, bytes - i));
  }
  if (s.layout == Layout::L3) {
    if (s.dtype == DType::F8_E8M0) gpu_tile_fp4(nullptr, nat.data(), nullptr, gpu.data(), g.rows, g.k);
    else gpu_tile_fp4(nat.data(), nullptr, gpu.data(), nullptr, g.rows, g.k);
  } else {
    gpu_tile_fp8(nat.data(), gpu.data(), g.rows, g.k);
  }
  retile(s.layout, s.dtype, g, nat.data(), cpu.data(), /*untile=*/false);
  retile(s.layout, s.dtype, g, cpu.data(), back.data(), /*untile=*/true);
  uint64_t diff = 0;
  for (uint64_t i = 0; i < bytes; i++) diff += gpu[i] != cpu[i];
  const bool ok = diff == 0 && back == nat;
  if (!ok)
    std::printf("FAIL %s: %llu of %llu bytes differ from the GPU tiling%s\n", what.c_str(), (unsigned long long)diff,
                (unsigned long long)bytes, back == nat ? "" : ", un-tiling does not restore the input");
  else if (!quiet)
    std::printf("ok   %-40s %10.1f MiB\n", what.c_str(), bytes / 1048576.0);
  ok ? ++passes : ++fails;
  return ok;
}

// The tiled shapes make_plan gives the checkpoint in `dir`, over every rank.
std::set<Shape> plan_shapes(const std::string& dir, int world) {
  Checkpoint ck = Checkpoint::open(dir);
  std::set<Shape> out;
  for (int r = 0; r < world; r++)
    for (const OutTensor& o : make_plan(ck, r, world).tensors)
      if (o.layout != Layout::Natural) out.insert({o.layout, o.dtype, o.shape});
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt;
  int world = 4;
  bool list = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--ckpt") ckpt = next();
    else if (a == "--world") world = std::stoi(next());
    else if (a == "--list") list = true;
    else die("usage: dsw_tile_test [--ckpt DIR [--world 4]] [--list]");
  }
  if (list && ckpt.empty()) die("--list needs --ckpt DIR");

  std::vector<Shape> shapes = kFlashShapes;
  if (!ckpt.empty()) {
    std::set<Shape> s = plan_shapes(ckpt, world);
    shapes.assign(s.begin(), s.end());
    if (list) {
      for (const Shape& x : shapes) {
        std::printf("    {Layout::%s, DType::%s, {", layout_name(x.layout), dtype_name(x.dtype));
        for (size_t i = 0; i < x.shape.size(); i++)
          std::printf("%s%llu", i ? ", " : "", (unsigned long long)x.shape[i]);
        std::printf("}},\n");
      }
      return 0;
    }
  }

  std::mt19937_64 rng(20261214);
  std::printf("%zu tiled shapes %s\n", shapes.size(),
              ckpt.empty() ? "of DeepSeek-V4.1-Flash's plan" : ("of the plan for " + ckpt).c_str());
  for (const Shape& s : shapes) check(s, rng, false);

  // random small geometries: N, K and stack sizes the tables above do not have
  const int before = passes;
  for (int it = 0; it < 300; it++) {
    const uint64_t k64 = 1 + rng() % 12, e = 1 + rng() % 5;
    switch (rng() % 4) {
      case 0: check({Layout::L1, DType::F8_E4M3, {8 * (1 + rng() % 40), 64 * k64}}, rng, true); break;
      case 1: check({Layout::L2, DType::BF16, {8 * (1 + rng() % 40), 32 * k64}}, rng, true); break;
      case 2: check({Layout::L3, DType::E2M1X2, {e, 16 * (1 + rng() % 20), 32 * k64}}, rng, true); break;
      case 3: check({Layout::L3, DType::F8_E8M0, {e, 16 * (1 + rng() % 20), 2 * k64}}, rng, true); break;
    }
  }
  std::printf("random small geometries: %d of 300 ok\n", passes - before);
  if (fails) std::printf("%d FAILED\n", fails);
  else std::printf("all %d passed: CPU tiling == GPU tiling, byte for byte\n", passes);
  return fails ? 1 : 0;
}
