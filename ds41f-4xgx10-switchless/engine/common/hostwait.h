// Host waits that park the core instead of spinning: DSGB10_HOST_WFE=1 on an aarch64 Linux host with
// FEAT_WFxT (GB10's cores have it). Off (unset or anything but 1) the waits spin exactly as before.
//
// park(p, old, ns) arms the core's exclusive monitor on *p with LDAXR and, if *p still holds `old`, waits in
// WFET until a write to that cache line (the GPU's over C2C, the NIC's, another core's) clears the monitor,
// the kernel's timer event stream fires, or `ns` nanoseconds pass. nap(ns) waits in WFET on the deadline alone.
// A spurious or early wake is harmless: every caller re-checks its condition and parks again. Parked cores
// draw far less power than spinning ones, which keeps a fleet under its thermal cap at full clock.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

namespace hostwait {

inline bool on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_HOST_WFE");
    if (!e || e[0] != '1' || e[1]) return false;
#if defined(__aarch64__) && defined(__linux__)
    if (getauxval(AT_HWCAP2) & (1UL << 31)) {  // HWCAP2_WFXT
      std::fprintf(stderr, "hostwait: host waits park in WFET instead of spinning (DSGB10_HOST_WFE=1)\n");
      return true;
    }
#endif
    std::fprintf(stderr, "hostwait: DSGB10_HOST_WFE=1, but this CPU has no WFET: waits spin as before\n");
    return false;
  }();
  return v;
}

// A wait's bound in nanoseconds from the environment (a positive integer), else `dflt`.
inline uint32_t env_ns(const char* name, uint32_t dflt) {
  const char* e = std::getenv(name);
  if (!e || !*e) return dflt;
  const long v = std::strtol(e, nullptr, 10);
  return v > 0 && v <= 100000000 ? (uint32_t)v : dflt;
}

#if defined(__aarch64__)
inline uint64_t ticks() {
  uint64_t t;
  asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t)::"memory");
  return t;
}
inline uint64_t deadline(uint32_t ns) {
  static const uint64_t f = [] {
    uint64_t v;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
  }();
  return ticks() + f * ns / 1000000000ull + 1;
}
inline void wfet(uint64_t dl) {
  register uint64_t x0 asm("x0") = dl;
  asm volatile(".inst 0xd5031000" ::"r"(x0) : "memory");  // wfet x0
}
inline uint64_t ldaxr(const uint64_t* p) {
  uint64_t v;
  asm volatile("ldaxr %0, [%1]" : "=r"(v) : "r"(p) : "memory");
  return v;
}
inline uint32_t ldaxr(const uint32_t* p) {
  uint32_t v;
  asm volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(p) : "memory");
  return v;
}
#endif

template <class T>
inline void park(const T* p, T old, uint32_t ns) {
#if defined(__aarch64__)
  const uint64_t dl = deadline(ns);
  if (ldaxr(p) == old) wfet(dl);
  asm volatile("clrex" ::: "memory");
#else
  (void)p, (void)old, (void)ns;
#endif
}

inline void nap(uint32_t ns) {
#if defined(__aarch64__)
  wfet(deadline(ns));
#else
  (void)ns;
#endif
}

}  // namespace hostwait
