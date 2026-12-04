#ifndef MARROW_CORE_LANE_H
#define MARROW_CORE_LANE_H

// Per-lane building blocks shared by the description, Clad's output, the generated code and the backends.
//
// A per-lane function is written once, templated on the scalar type T: float for the CPU lane loop and the GPU thread,
// double for the reference, trace::Sym for the tracer. The math it calls goes through lx::, so that each T picks its
// own implementation (std:: or the device's for float/double, a graph node for trace::Sym).

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LX_HD __host__ __device__
#else
#define LX_HD
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define LX_DEVICE 1
#endif

#define LX_INLINE LX_HD __attribute__((always_inline)) inline

namespace lx {

  // Unqualified calls after the using-declarations: std:: for float and double, trace:: (found by ADL) for trace::Sym.
  template <class T>
  LX_INLINE T sqrt(T x) {
    using std::sqrt;
    return sqrt(x);
  }
  template <class T>
  LX_INLINE T sin(T x) {
    using std::sin;
    return sin(x);
  }
  template <class T>
  LX_INLINE T cos(T x) {
    using std::cos;
    return cos(x);
  }
  template <class T>
  LX_INLINE T atan2(T y, T x) {
    using std::atan2;
    return atan2(y, x);
  }
  template <class T>
  LX_INLINE T abs(T x) {
    using std::abs;
    return abs(x);
  }
  template <class T>
  LX_INLINE T copysign(T x, T y) {
    using std::copysign;
    return copysign(x, y);
  }

  // Branch-free choices. For float and double these are plain comparisons and ternaries, which the lane loop turns into
  // blends; for trace::Sym they are graph nodes (overloads in tracer.h).
  template <class T>
  LX_INLINE bool lt(T a, T b) {
    return a < b;
  }
  // From the bits, so that -ffinite-math-only cannot fold it to true.
  LX_INLINE bool is_finite(float x) {
    unsigned u;
    __builtin_memcpy(&u, &x, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
  }
  LX_INLINE bool is_finite(double x) {
    unsigned long long u;
    __builtin_memcpy(&u, &x, sizeof u);
    return (u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
  }
  template <class T>
  LX_INLINE T select(bool c, T a, T b) {
    return c ? a : b;
  }

  // Hooks for the accuracy analysis, no-ops on numbers: probe() names an intermediate value (the tracer can then print it
  // as FPCore for Herbie), cut() lets the tracer treat a value as a free input (so that, e.g., the Jacobian is analysed
  // as a function of the path length rather than of the whole path solve). Overloads for trace::Sym in tracer.h.
#ifdef MARROW_PROBE_SINK
  // analysis builds: the numeric values go to a sink the test defines (e.g. to compare float with double per probe)
  void probe_sink(const char*, double);
  template <class T>
  inline void probe(const char* name, const T& v) {
    probe_sink(name, (double)v);
  }
#else
  template <class T>
  LX_INLINE void probe(const char*, const T&) {}
#endif
  template <class T>
  LX_INLINE T cut(const char*, T v) {
    return v;
  }

}  // namespace lx

#endif
