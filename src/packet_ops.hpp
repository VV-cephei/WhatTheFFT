#pragma once
#include <cstring>
#include <type_traits>

// GCC and Clang provide the same vector syntax on SSE2, Neon and Wasm.
// A user array may be unaligned for the vector type. Copy its bits without
// casting a pointer to an unrelated type.
namespace wtfft {

namespace packet {
using Float = float __attribute__((vector_size(16)));
using Double = double __attribute__((vector_size(16)));
template <class T> struct Ops {
  static constexpr int L = 16 / sizeof(T);
  using V = std::conditional_t<L == 2, Double, Float>;
  static V splat(T a) { return V{} + a; }
  static V madd(V a, V b, V c) { return a * b + c; }
  static V submul(V a, V b, V c) { return a * b - c; }
  static V load(const T *p) {
    V x;
    std::memcpy(&x, p, sizeof(x));
    return x;
  }
  static void store(T *p, V x) { std::memcpy(p, &x, sizeof(x)); }
  template <class Z> static Z split(const T *p) {
    V a = load(p), b = load(p + L);
    if constexpr (L == 2)
      return {V{a[0], b[0]}, V{a[1], b[1]}};
    else
      return {V{a[0], a[2], b[0], b[2]}, V{a[1], a[3], b[1], b[3]}};
  }
  static void join(T *p, V x, V y) {
    if constexpr (L == 2) {
      store(p, V{x[0], y[0]});
      store(p + L, V{x[1], y[1]});
    } else {
      store(p, V{x[0], y[0], x[1], y[1]});
      store(p + L, V{x[2], y[2], x[3], y[3]});
    }
  }
  static void transpose(V *rows) {
    if constexpr (L == 2) {
      V u = {rows[0][0], rows[1][0]}, v = {rows[0][1], rows[1][1]};
      rows[0] = u;
      rows[1] = v;
    } else {
      V u0 = V{rows[0][0], rows[1][0], rows[0][1], rows[1][1]};
      V u1 = V{rows[0][2], rows[1][2], rows[0][3], rows[1][3]};
      V u2 = V{rows[2][0], rows[3][0], rows[2][1], rows[3][1]};
      V u3 = V{rows[2][2], rows[3][2], rows[2][3], rows[3][3]};
      rows[0] = V{u0[0], u0[1], u2[0], u2[1]};
      rows[1] = V{u0[2], u0[3], u2[2], u2[3]};
      rows[2] = V{u1[0], u1[1], u3[0], u3[1]};
      rows[3] = V{u1[2], u1[3], u3[2], u3[3]};
    }
  }
};
} // namespace packet
} // namespace wtfft
