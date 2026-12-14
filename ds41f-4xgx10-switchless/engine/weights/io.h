// Host-side helpers shared by the converter, verifier and loader: CRC32C, aligned buffers and
// O_DIRECT reads of arbitrary (unaligned) byte ranges.
#pragma once
#if defined(__aarch64__)
#include <arm_acle.h>
#elif defined(__x86_64__) && defined(__SSE4_2__)
#include <nmmintrin.h>
#endif
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/check.h"
#include "weights/dsw.h"

namespace dsw {

// CRC32C (Castagnoli, reflected polynomial 0x82F63B78). crc32c() is chosen at compile time: the ARMv8
// CRC instructions on aarch64 (the Sparks), SSE4.2's crc32 on x86_64 when the compiler targets SSE4.2
// (-msse4.2, which the weight-tools-only build adds), and otherwise the portable table version,
// crc32c_sw. All give the same value and are chainable: crc32c(b, crc32c(a)) == crc32c(a+b).
// tests/crc_test.cpp checks them against each other and the standard check values.

namespace crc32c_detail {
// Slicing-by-8 tables: t[0] is the byte-at-a-time table, t[k][b] the CRC of byte b followed by k zeros.
constexpr std::array<std::array<uint32_t, 256>, 8> make_tables() {
  std::array<std::array<uint32_t, 256>, 8> t{};
  for (uint32_t b = 0; b < 256; b++) {
    uint32_t c = b;
    for (int i = 0; i < 8; i++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1)));
    t[0][b] = c;
  }
  for (int k = 1; k < 8; k++)
    for (uint32_t b = 0; b < 256; b++) t[k][b] = (t[k - 1][b] >> 8) ^ t[0][t[k - 1][b] & 0xff];
  return t;
}
inline constexpr auto kTables = make_tables();
}  // namespace crc32c_detail

// Portable CRC32C (no special instructions), 8 bytes a step on little-endian hosts.
inline uint32_t crc32c_sw(const void* data, size_t n, uint32_t crc = 0) {
  const auto& t = crc32c_detail::kTables;
  auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  if constexpr (std::endian::native == std::endian::little) {
    while (n >= 8) {
      uint32_t lo, hi;
      std::memcpy(&lo, p, 4);
      std::memcpy(&hi, p + 4, 4);
      lo ^= crc;
      crc = t[7][lo & 0xff] ^ t[6][(lo >> 8) & 0xff] ^ t[5][(lo >> 16) & 0xff] ^ t[4][lo >> 24] ^
            t[3][hi & 0xff] ^ t[2][(hi >> 8) & 0xff] ^ t[1][(hi >> 16) & 0xff] ^ t[0][hi >> 24];
      p += 8;
      n -= 8;
    }
  }
  while (n--) crc = (crc >> 8) ^ t[0][(crc ^ *p++) & 0xff];
  return ~crc;
}

#if defined(__aarch64__)
#define DSW_CRC32C_HW "ARMv8 CRC instructions"
// CRC32C with the ARMv8 CRC instructions.
__attribute__((target("+crc"))) inline uint32_t crc32c_hw(const void* data, size_t n, uint32_t crc = 0) {
  auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  while (n && (reinterpret_cast<uintptr_t>(p) & 7)) {
    crc = __crc32cb(crc, *p++);
    n--;
  }
  while (n >= 32) {
    uint64_t v[4];
    std::memcpy(v, p, 32);
    crc = __crc32cd(crc, v[0]);
    crc = __crc32cd(crc, v[1]);
    crc = __crc32cd(crc, v[2]);
    crc = __crc32cd(crc, v[3]);
    p += 32;
    n -= 32;
  }
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    n -= 8;
  }
  while (n--) crc = __crc32cb(crc, *p++);
  return ~crc;
}
#elif defined(__x86_64__) && defined(__SSE4_2__)
#define DSW_CRC32C_HW "SSE4.2 crc32"
// CRC32C with SSE4.2's crc32 instruction (the 64-bit form keeps the CRC in the low 32 bits).
inline uint32_t crc32c_hw(const void* data, size_t n, uint32_t crc = 0) {
  auto* p = static_cast<const uint8_t*>(data);
  uint64_t c = ~crc;
  while (n && (reinterpret_cast<uintptr_t>(p) & 7)) {
    c = _mm_crc32_u8(uint32_t(c), *p++);
    n--;
  }
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    c = _mm_crc32_u64(c, v);
    p += 8;
    n -= 8;
  }
  while (n--) c = _mm_crc32_u8(uint32_t(c), *p++);
  return ~uint32_t(c);
}
#endif

#ifdef DSW_CRC32C_HW
inline constexpr const char* kCrc32cImpl = DSW_CRC32C_HW;
inline uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0) { return crc32c_hw(data, n, crc); }
#else
inline constexpr const char* kCrc32cImpl = "portable table";
inline uint32_t crc32c(const void* data, size_t n, uint32_t crc = 0) { return crc32c_sw(data, n, crc); }
#endif

inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A kAlign-aligned host buffer (for O_DIRECT).
struct AlignedBuf {
  uint8_t* p = nullptr;
  size_t cap = 0;
  AlignedBuf() = default;
  explicit AlignedBuf(size_t n) { reserve(n); }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  ~AlignedBuf() { std::free(p); }
  void reserve(size_t n) {
    n = align_up(n);
    if (n <= cap) return;
    std::free(p);
    void* q = nullptr;
    if (posix_memalign(&q, kAlign, n)) die("posix_memalign(%zu) failed", n);
    p = static_cast<uint8_t*>(q);
    cap = n;
  }
};

inline int open_or_die(const std::string& path, int flags, mode_t mode = 0644) {
  int fd = ::open(path.c_str(), flags, mode);
  if (fd < 0) die("open %s: %s", path.c_str(), std::strerror(errno));
  return fd;
}

// pread/pwrite the whole range or die. With O_DIRECT, buf, off and n must be kAlign-aligned.
inline void pread_all(int fd, void* buf, size_t n, uint64_t off) {
  auto* p = static_cast<uint8_t*>(buf);
  while (n) {
    ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("pread(%zu at %llu): %s", n, (unsigned long long)off, r ? std::strerror(errno) : "EOF");
    p += r;
    off += r;
    n -= r;
  }
}
inline void pwrite_all(int fd, const void* buf, size_t n, uint64_t off) {
  auto* p = static_cast<const uint8_t*>(buf);
  while (n) {
    ssize_t r = ::pwrite(fd, p, n, static_cast<off_t>(off));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("pwrite(%zu at %llu): %s", n, (unsigned long long)off, std::strerror(errno));
    p += r;
    off += r;
    n -= r;
  }
}

// Reads [off, off+n) of an O_DIRECT fd into dst (any alignment) through `scratch`, in pieces of at
// most `chunk` bytes. The file must extend to at least align_up(off+n) or end exactly at off+n.
inline void direct_read(int fd, uint64_t file_size, uint64_t off, uint64_t n, uint8_t* dst, AlignedBuf& scratch,
                        uint64_t chunk = 64ull << 20) {
  while (n) {
    uint64_t a0 = off / kAlign * kAlign;
    uint64_t take = std::min<uint64_t>(n, chunk - (off - a0));
    uint64_t a1 = align_up(off + take);
    uint64_t len = a1 - a0;
    scratch.reserve(len);
    // the last block of a file may be short; O_DIRECT reads it fine as long as the request is aligned
    uint64_t want = std::min<uint64_t>(len, align_up(file_size) - a0);
    auto* p = scratch.p;
    uint64_t got = 0;
    while (got < want) {
      ssize_t r = ::pread(fd, p + got, want - got, static_cast<off_t>(a0 + got));
      if (r < 0 && errno == EINTR) continue;
      if (r < 0) die("pread O_DIRECT(%llu at %llu): %s", (unsigned long long)(want - got),
                     (unsigned long long)(a0 + got), std::strerror(errno));
      if (r == 0) break;  // EOF inside the final partial block
      got += r;
    }
    if (got < off - a0 + take) die("short read at %llu", (unsigned long long)off);
    std::memcpy(dst, p + (off - a0), take);
    dst += take;
    off += take;
    n -= take;
  }
}

inline uint64_t file_size_of(int fd) {
  off_t end = ::lseek(fd, 0, SEEK_END);
  if (end < 0) die("lseek: %s", std::strerror(errno));
  return static_cast<uint64_t>(end);
}

}  // namespace dsw
