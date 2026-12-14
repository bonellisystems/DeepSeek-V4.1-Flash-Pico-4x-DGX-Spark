// dsw_crc_test: the CRC32C this build uses (weights/io.h: ARMv8 CRC instructions, SSE4.2 or the
// portable table version, chosen at compile time) and the portable version both give the standard
// check values and agree with a bit-at-a-time reference on every length 0-512 at every alignment 0-15,
// on large buffers, and when chained. The rank files' CRCs are these, so a file written on one machine
// checks on another. Exit 0 when every check passes.
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "weights/io.h"

using namespace dsw;

namespace {

int fails = 0;
long checks = 0;

uint32_t crc_bitwise(const uint8_t* p, size_t n, uint32_t crc = 0) {
  crc = ~crc;
  while (n--) {
    crc ^= *p++;
    for (int i = 0; i < 8; i++) crc = (crc >> 1) ^ (0x82F63B78u & (0u - (crc & 1)));
  }
  return ~crc;
}

void expect(uint32_t got, uint32_t want, const std::string& what) {
  checks++;
  if (got == want) return;
  if (++fails <= 20) std::printf("FAIL %s: %08x, want %08x\n", what.c_str(), got, want);
}

using Fn = uint32_t (*)(const void*, size_t, uint32_t);

void check_impl(const char* name, Fn f) {
  // check values: "123456789" (the CRC catalogue's), and RFC 3720 B.4's iSCSI test vectors
  const char* digits = "123456789";
  uint8_t zeros[32] = {}, ones[32], inc[32], dec[32];
  for (int i = 0; i < 32; i++) ones[i] = 0xff, inc[i] = uint8_t(i), dec[i] = uint8_t(31 - i);
  expect(f(digits, 9, 0), 0xE3069283u, std::string(name) + " \"123456789\"");
  expect(f(zeros, 32, 0), 0x8A9136AAu, std::string(name) + " 32 x 00");
  expect(f(ones, 32, 0), 0x62A8AB43u, std::string(name) + " 32 x ff");
  expect(f(inc, 32, 0), 0x46DD794Eu, std::string(name) + " 00..1f");
  expect(f(dec, 32, 0), 0x113FDB5Cu, std::string(name) + " 1f..00");
  expect(f(digits, 0, 0), 0u, std::string(name) + " empty");

  std::mt19937_64 rng(42);
  std::vector<uint8_t> buf((8 << 20) + 64);
  for (auto& b : buf) b = uint8_t(rng());
  for (size_t off = 0; off < 16; off++)
    for (size_t n = 0; n <= 512; n++)
      expect(f(buf.data() + off, n, 0), crc_bitwise(buf.data() + off, n),
             std::string(name) + " offset " + std::to_string(off) + " length " + std::to_string(n));
  for (size_t n : {size_t(4096), size_t(65537), size_t(1) << 20, (size_t(8) << 20) + 13}) {
    const size_t off = rng() % 16;
    expect(f(buf.data() + off, n, 0), crc_bitwise(buf.data() + off, n),
           std::string(name) + " " + std::to_string(n) + " bytes");
  }
  for (int i = 0; i < 2000; i++) {  // chaining: crc32c(b, crc32c(a)) == crc32c(a + b)
    const size_t n = rng() % 5000, cut = n ? rng() % (n + 1) : 0, off = rng() % 1024;
    const uint8_t* p = buf.data() + off;
    expect(f(p + cut, n - cut, f(p, cut, 0)), crc_bitwise(p, n), std::string(name) + " chained");
  }
}

}  // namespace

int main() {
  std::printf("crc32c here: %s\n", kCrc32cImpl);
  check_impl("crc32c", [](const void* p, size_t n, uint32_t c) { return crc32c(p, n, c); });
  check_impl("crc32c_sw", [](const void* p, size_t n, uint32_t c) { return crc32c_sw(p, n, c); });
#ifdef DSW_CRC32C_HW
  check_impl("crc32c_hw", [](const void* p, size_t n, uint32_t c) { return crc32c_hw(p, n, c); });
#endif
  if (fails) {
    std::printf("%d of %ld checks FAILED\n", fails, checks);
    return 1;
  }
  std::printf("all %ld checks passed (%s and the portable version)\n", checks, kCrc32cImpl);
  return 0;
}
