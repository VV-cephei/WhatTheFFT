#pragma once

#include "kernel.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

#include "packet_odd.hpp"
namespace wtfft {
// Pack independent transforms in 128-bit vectors. The Stockham steps work
// on separate real and imaginary vectors. Only the input and output passes
// touch interleaved data.
template <class T, bool Real = false> class Packet final : public Kernel<T> {
  using O = packet::Ops<T>;
  static constexpr int L = O::L;
  using V = typename O::V;
  static constexpr int kept(int r) { return Real ? r / 2 + 1 : r; }
  struct Z {
    V x, y;
    Z operator+(Z a) const { return {x + a.x, y + a.y}; }
    Z operator-(Z a) const { return {x - a.x, y - a.y}; }
    Z operator*(T s) const { return {x * s, y * s}; }
    Z operator*(Z a) const { return {x * a.x - y * a.y, x * a.y + y * a.x}; }
    Z turn() const { return {-y, x}; }
  };
  // Every later digit keeps the same packet boundaries as the first.
  // For example, a seven-bin digit in four lanes uses bins [0,1,2,3]
  // and [3,4,5,6]. The duplicate always has identical inputs and phase.
  int n, first, blocks;
  bool swap, inverse;
  T scale;
  struct Stage {
    int width, r;
    // Only the final stage writes to the caller's unpadded array.
    std::vector<int> offsets;
    std::vector<Z> weights;
    Pair<T> roots[13] = {};
    Stage(int w, int r, int first, bool last)
        : width((w / first) * ((kept(first) + L - 1) / L)), r(r) {
      weights.reserve(width * (r - 1));
      if (last)
        offsets.reserve(width);
      for (int b = 0; b < w; b += first)
        for (int h = 0; h < kept(first); h += L) {
          const int t = b + std::min(h, kept(first) - L);
          if (last)
            offsets.push_back(t);
          for (int k = 1; k < r; k++) {
            Z a;
            for (int j = 0; j < L; j++) {
              auto u = Pair<T>::root(k * (t + j), w * r);
              a.x[j] = u.r;
              a.y[j] = u.i;
            }
            weights.push_back(a);
          }
        }
      if (r == 7 || r == 11 || r == 13)
        for (int k = 0; k < r; k++)
          roots[k] = Pair<T>::root(k, r);
    }
  };
  std::vector<Stage> stages;
  std::unique_ptr<Z[]> data;
  Pair<T> first_roots[13] = {};
  std::unique_ptr<packet::Odd<T>> large;
  std::vector<Pair<T>> last_roots;
  // The compact real transform keeps only the independent bins.
  // A reverse traversal consumes the same packets in reverse stage order.
  template <bool Inverse> void odd_start(const T *x, T *y, Z *p) const {
    const int step = n / first, g = kept(first), k = (g + L - 1) / L;
    T z[2 * packet::Odd<T>::limit];
    for (int j = 0; j < step; j++) {
      if constexpr (Inverse) {
        for (int t = 0; t < k; t++)
          put(z + 2 * std::min(t * L, g - L), p[j * k + t], false);
        large->template apply<true, true>(z, y + j, 1, step);
      } else {
        large->template apply<Real>(x + (Real ? j : 2 * j), z, step);
        for (int t = 0; t < k; t++) {
          auto v = load(z + 2 * std::min(t * L, g - L));
          if (swap)
            std::swap(v.x, v.y);
          p[j * k + t] = v;
        }
      }
    }
  }
  static Z load(const T *p) { return O::template split<Z>(p); }
  static void put(T *p, Z z, bool swap) {
    O::join(p, swap ? z.y : z.x, swap ? z.x : z.y);
  }

  void store(T *p, Z z) const { put(p, z, swap); }
  template <int R> static inline void dft(Z *z, const Pair<T> *roots) {
    if constexpr (R == 2) {
      Z a = z[0];
      z[0] = a + z[1];
      z[1] = a - z[1];
    } else if constexpr (R == 3) {
      Z a = z[1] + z[2], b = z[0] - a * T(.5),
        c = (z[1] - z[2]).turn() * T(.86602540378443864676);
      z[0] = z[0] + a;
      z[1] = b + c;
      z[2] = b - c;
    } else if constexpr (R == 4) {
      Z a = z[0] + z[2], b = z[0] - z[2], c = z[1] + z[3], d = (z[1] - z[3]).turn();
      z[0] = a + c;
      z[1] = b + d;
      z[2] = a - c;
      z[3] = b - d;
    } else if constexpr (R == 5) {
      Z a = z[1] + z[4], b = z[2] + z[3], c = (z[1] - z[4]).turn(),
        d = (z[2] - z[3]).turn();
      Z f = z[0] - (a + b) * T(.25), g = (a - b) * T(.5590169943749474241);
      constexpr T s = T(.95105651629515357212), t = T(.58778525229247312917);
      Z u = c * s + d * t, v = c * t - d * s;
      z[0] = z[0] + a + b;
      z[1] = f + g + u;
      z[4] = f + g - u;
      z[2] = f - g + v;
      z[3] = f - g - v;
    } else if constexpr (R == 9) {
      // Two radix-three stages need only four internal rotations.
      Z a[3][3];
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++)
          a[i][k] = z[i + 3 * k];
        dft<3>(a[i], roots);
      }
      auto rotate = [](Z u, T x, T y) { return u * x + u.turn() * y; };
      for (int k = 0; k < 2; k++)
        a[k + 1][2 - k] =
            rotate(a[k + 1][2 - k], .173648177666930349, .984807753012208059);
      a[1][1] = rotate(a[1][1], .766044443118978035, .642787609686539326);
      a[2][2] = rotate(a[2][2], -.939692620785908384, .342020143325668733);
      for (int j = 0; j < 3; j++) {
        Z b[] = {a[0][j], a[1][j], a[2][j]};
        dft<3>(b, roots);
        for (int k = 0; k < 3; k++)
          z[j + 3 * k] = b[k];
      }
    } else if constexpr (R == 8) {
      Z e[4] = {z[0], z[2], z[4], z[6]}, o[4] = {z[1], z[3], z[5], z[7]};
      dft<4>(e, roots);
      dft<4>(o, roots);
      constexpr T h = T(.7071067811865475244);
      o[1] = (o[1] + o[1].turn()) * h;
      o[2] = o[2].turn();
      o[3] = (o[3].turn() - o[3]) * h;
      for (int k = 0; k < 4; k++) {
        z[k] = e[k] + o[k];
        z[k + 4] = e[k] - o[k];
      }
    } else if constexpr (R == 6 || R == 10) {
      // Two coprime digits. No phase factors between the stages.
      constexpr int h = R / 2;
      Z a[h], b[h];
#pragma GCC unroll 6
      for (int k = 0; k < h; k++) {
        Z c = z[2 * k], d = z[(2 * k + h) % R];
        a[k] = c + d;
        b[k] = c - d;
      }
      dft<h>(a, roots);
      dft<h>(b, roots);
      for (int j = 0; j < R; j++)
        z[j] = (j & 1) ? b[j % h] : a[j % h];
    } else {
      static_assert(R == 7 || R == 11 || R == 13);
      constexpr int h = R / 2;
      Z a[h], b[h], dc = z[0];
#pragma GCC unroll 6
      for (int k = 0; k < h; k++) {
        a[k] = z[k + 1] + z[R - 1 - k];
        b[k] = (z[k + 1] - z[R - 1 - k]).turn();
        dc = dc + a[k];
      }
#pragma GCC unroll 6
      for (int j = 1; j <= h; j++) {
        Z p = z[0], q = {};
#pragma GCC unroll 6
        for (int k = 0; k < h; k++) {
          auto root = roots[j * (k + 1) % R];
          p = p + a[k] * root.r;
          q = q + b[k] * root.i;
        }
        z[j] = p + q;
        z[R - j] = p - q;
      }
      z[0] = dc;
    }
  }

  // Exchange components at the input and output of a forward transform.
  // The internal butterflies always use the positive exponential.
  template <int R> void start(const T *x, Z *dst) const {
    int groups = n / R;
    constexpr int K = (R + L - 1) / L;
    for (int i = 0; i < groups; i += L) {
      // Repeat the end of the preceding tile for a partial group.
      int j = std::min(i, groups - L);
      Z z[R];
      for (int k = 0; k < R; k++) {
        z[k] = load(x + 2 * (j + k * groups));
        if (swap)
          std::swap(z[k].x, z[k].y);
      }
      dft<R>(z, first_roots);
      // Transpose the contiguous columns into contiguous frequency bins.
      for (int c = 0; c < K; c++) {
        int f = std::min(c * L, R - L);
        for (int k = 0; k < L; k++) {
          if constexpr (L == 2)
            dst[(j + k) * K + c] = {V{z[f].x[k], z[f + 1].x[k]},
                                    V{z[f].y[k], z[f + 1].y[k]}};
          else
            dst[(j + k) * K + c] = {
                V{z[f].x[k], z[f + 1].x[k], z[f + 2].x[k], z[f + 3].x[k]},
                V{z[f].y[k], z[f + 1].y[k], z[f + 2].y[k], z[f + 3].y[k]}};
        }
      }
    }
  }

  // On x86, fold two interleaved columns in registers before the
  // transpose. The normal 4-by-4 transpose is cheaper on Wasm.
  void four(const T *x, Z *dst) const {
    if constexpr (L == 4) {
      int m = n / 4;
      for (int t = 0; t < m; t += 2) {
        int i = std::min(t, m - 2);
        V a[4];
        for (int k = 0; k < 4; k++)
          std::memcpy(a + k, x + 2 * (i + k * m), sizeof(V));
        V p = a[0] + a[2], q = a[0] - a[2], r = a[1] + a[3], s = a[1] - a[3];
        V k = V{-s[1], s[0], -s[3], s[2]};
        V u = p + r, v = q + k, w = p - r, z = q - k;
        if (swap)
          std::swap(v, z);
        for (int h = 0; h < 2; h++) {
          int j = 2 * h;
          V row0{u[j], v[j], w[j], z[j]},
              row1{u[j + 1], v[j + 1], w[j + 1], z[j + 1]};
          dst[i + h] = swap ? Z{row1, row0} : Z{row0, row1};
        }
      }
    }
  }

  // Natural order survives every stage when the first digit
  // fills its packets. Then a radix-four pass needs no offset table.
  template <int R, bool Last, bool Packed = false, bool Swap = false,
            bool Scale = false, int Width = 0>
  void stage(const Stage &s, const Z *__restrict x, Z *__restrict dst,
             T *__restrict y) const {
    int w = Width ? Width : s.width, step = Last ? w : blocks / R;
    for (int i = 0; i < step; i += w) {
      const Z *tw = s.weights.data();
      for (int t = 0; t < w; t++) {
        Z z[R];
        z[0] = x[i + t];
        for (int k = 1; k < R; k++)
          z[k] = x[i + t + k * step] * tw[k - 1];
        dft<R>(z, s.roots);
        for (int k = 0; k < R; k++) {
          if constexpr (!Last)
            dst[R * i + t + k * w] = z[k];
          else if constexpr (Packed)
            put(y + 2 * L * (t + k * w), Scale ? z[k] * scale : z[k], Swap);
          else
            store(y + 2 * (s.offsets[t] + k * (n / R)),
                  scale == T(1) ? z[k] : z[k] * scale);
        }
        tw += R - 1;
      }
      if constexpr (Last)
        break;
    }
  }
  template <bool Last> void straight(const Stage &s, const Z *a, Z *b, T *y) const {
    if constexpr (!Last) {
      if (s.width == 1)
        stage<4, false, true, false, false, 1>(s, a, b, y);
      else if (s.width == 4)
        stage<4, false, true, false, false, 4>(s, a, b, y);
      else
        stage<4, false, true>(s, a, b, y);
    } else if (swap) {
      if (scale == T(1))
        stage<4, true, true, true, false>(s, a, b, y);
      else
        stage<4, true, true, true, true>(s, a, b, y);
    } else {
      if (scale == T(1))
        stage<4, true, true, false, false>(s, a, b, y);
      else
        stage<4, true, true, false, true>(s, a, b, y);
    }
  }
  // The smaller of two nonsmooth prime factors occupies the outer
  // stage. In this direction its dot products share their even parts.
  template <bool Reverse>
  void outer(const Stage &s, const Z *a, Z *b, const T *x, T *y) const {
    int h = s.r / 2, step = n / s.r;
    for (int t = 0; t < s.width; t++) {
      auto tw = s.weights.data() + t * (s.r - 1);
      auto read = [&](int k) {
        if constexpr (Reverse)
          return gather(x, s.offsets[t] + k * step);
        else {
          auto z = a[k * s.width + t];
          return k ? z * tw[k - 1] : z;
        }
      };
      auto write = [&](int k, Z z) {
        if constexpr (Reverse)
          b[t + k * s.width] = k ? z * tw[k - 1] : z;
        else if constexpr (Real)
          scatter(y, s.offsets[t] + k * step, z);
        else
          store(y + 2 * (s.offsets[t] + k * step), scale == T(1) ? z : z * scale);
      };
      Z even[30], odd[30], zero = read(0), dc = zero;
      for (int j = 0; j < h; j++) {
        Z u = read(j + 1), v = read(s.r - 1 - j);
        even[j] = u + v;
        odd[j] = u - v;
        dc = dc + even[j];
      }
      write(0, dc);
      auto w = last_roots.data();
      for (int j = 0; j < h; j++) {
        Z u = zero, v{};
        for (int k = 0; k < h; k++) {
          u = u + even[k] * w[k].r;
          v = v + odd[k] * w[k].i;
        }
        write(j + 1, u + v.turn());
        write(s.r - 1 - j, u - v.turn());
        w += h;
      }
    }
  }
  template <bool Last> void pass(const Stage &s, const Z *a, Z *b, T *out) const {

    if constexpr (Last)
      if (s.r > 13)
        return outer<false>(s, a, nullptr, nullptr, out);
    if (s.r == 4 && first % L == 0)
      return straight<Last>(s, a, b, out);
    switch (s.r) {
#define WTFFT_STEP(K)                                                               \
  case K:                                                                           \
    return stage<K, Last>(s, a, b, out)
      WTFFT_STEP(2);
      WTFFT_STEP(3);
      WTFFT_STEP(4);
      WTFFT_STEP(5);
      WTFFT_STEP(6);
      WTFFT_STEP(7);
      WTFFT_STEP(8);
      WTFFT_STEP(10);
      WTFFT_STEP(11);
      WTFFT_STEP(13);

#undef WTFFT_STEP
    }
  }

  static V reverse(V a) {
    if constexpr (L == 2)
      return V{a[1], a[0]};
    else
      return V{a[3], a[2], a[1], a[0]};
  }

  // A real, odd radix r needs just bins 0 through floor(r/2).
  // Give each surviving bin its own transform of the remaining digits.
  // The zero bin costs one redundant real mirror but avoids a second plan.
  template <int R, bool Inverse> void real_digit(const T *x, T *y, Z *p) const {
    constexpr int H = R / 2, G = H + 1, K = (G + L - 1) / L;
    static_assert(G >= L);
    int m = n / R;
    for (int j = 0; j < m; j += L) {
      int i = std::min(j, m - L);
      Z z[G]{};
      V a[R];
      if constexpr (!Inverse) {
        for (int k = 0; k < R; k++)
          std::memcpy(a + k, x + k * m + i, sizeof(V));
        V c[H], d[H];
        z[0] = {a[0], V{}};
        for (int k = 0; k < H; k++) {
          c[k] = a[k + 1] + a[R - 1 - k];
          d[k] = a[k + 1] - a[R - 1 - k];
          z[0].x += c[k];
        }
#pragma GCC unroll 6
        for (int t = 1; t <= H; t++) {
          V r = a[0], u = {};
#pragma GCC unroll 6
          for (int k = 0; k < H; k++) {
            auto w = first_roots[t * (k + 1) % R];
            r += w.r * c[k];
            u += w.i * d[k];
          }
          z[t] = {r, u};
        }
      }
#pragma GCC unroll 4
      for (int u = 0; u < K; u++) {
        int f = std::min(u * L, G - L);
        V r[L], d[L];
        for (int t = 0; t < L; t++) {
          auto v = Inverse ? p[(i + t) * K + u] : z[f + t];
          r[t] = v.x;
          d[t] = v.y;
        }
        packet::Ops<T>::transpose(r);
        packet::Ops<T>::transpose(d);
        for (int t = 0; t < L; t++) {
          if constexpr (Inverse)
            z[f + t] = {r[t], d[t]};
          else
            p[(i + t) * K + u] = {r[t], d[t]};
        }
      }
      if constexpr (Inverse) {
        V dc = z[0].x;
        for (int k = 1; k <= H; k++)
          dc += z[k].x + z[k].x;
        a[0] = dc;
#pragma GCC unroll 6
        for (int t = 1; t <= H; t++) {
          V r = z[0].x, u = {};
#pragma GCC unroll 6
          for (int k = 1; k <= H; k++) {
            auto w = first_roots[t * k % R];
            r += (T(2) * w.r) * z[k].x;
            u += (T(2) * w.i) * z[k].y;
          }
          a[t] = r - u;
          a[R - t] = r + u;
        }
        for (int k = 0; k < R; k++) {
          V b = scale == T(1) ? a[k] : a[k] * scale;
          std::memcpy(y + k * m + i, &b, sizeof(V));
        }
      }
    }
  }
  template <bool Inverse> void real_start(const T *x, T *y, Z *p) const {
    switch (first) {
    case 3:
      if constexpr (L == 2)
        real_digit<3, Inverse>(x, y, p);
      break;
    case 5:
      if constexpr (L == 2)
        real_digit<5, Inverse>(x, y, p);
      break;
    case 7:
      real_digit<7, Inverse>(x, y, p);
      break;
    case 9:
      real_digit<9, Inverse>(x, y, p);
      break;
    case 11:
      real_digit<11, Inverse>(x, y, p);
      break;
    case 13:
      real_digit<13, Inverse>(x, y, p);
      break;
    default:
      odd_start<Inverse>(x, y, p);
    }
  }
  // For bin t in the first half, t+r*j is either in the public
  // spectrum or its conjugate belongs at n-(t+r*j).
  // A packet never straddles the half-spectrum, even for the
  // middle column. Its last valid bin there is exactly floor(n/2).
  Z gather(const T *x, int f) const {
    if (f > n / 2) {
      auto z = load(x + 2 * (n - f - L + 1));
      return {reverse(z.x), -reverse(z.y)};
    }
    auto z = load(x + 2 * f);
    if (f == 0)
      z.y[0] = T(0);
    return z;
  }
  void scatter(T *y, int f, Z z) const {
    if (scale != T(1))
      z = z * scale;
    if (f > n / 2)
      store(y + 2 * (n - f - L + 1), {reverse(z.x), reverse(z.y)});
    else
      store(y + 2 * f, {z.x, -z.y});
  }
  template <int R, bool Inverse, bool Boundary>
  void real_step(const Stage &s, const Z *__restrict a, Z *__restrict b, const T *x,
                 T *y) const {
    int w = s.width, step = Boundary ? w : blocks / R;
    for (int i = 0; i < step; i += w) {
      const Z *tw = s.weights.data();
      for (int t = 0; t < w; t++) {
        Z z[R];
        if constexpr (Inverse) {
          for (int k = 0; k < R; k++) {
            if constexpr (Boundary)
              z[k] = gather(x, s.offsets[t] + k * (n / R));
            else
              z[k] = a[R * i + t + k * w];
          }
          dft<R>(z, s.roots);
          b[i + t] = z[0];
          for (int k = 1; k < R; k++)
            b[i + t + k * step] = z[k] * tw[k - 1];
        } else {
          z[0] = a[i + t];
          for (int k = 1; k < R; k++)
            z[k] = a[i + t + k * step] * tw[k - 1];
          dft<R>(z, s.roots);
          for (int k = 0; k < R; k++) {
            if constexpr (Boundary)
              scatter(y, s.offsets[t] + k * (n / R), z[k]);
            else
              b[R * i + t + k * w] = z[k];
          }
        }
        tw += R - 1;
      }
      if constexpr (Boundary)
        break;
    }
  }
  template <bool Inverse, bool Boundary>
  void real_pass(const Stage &s, const Z *a, Z *b, const T *x, T *y) const {
    if constexpr (Boundary)
      if (s.r > 13)
        return outer<Inverse>(s, a, b, x, y);
    switch (s.r) {
#define WTFFT_REAL_STEP(K)                                                          \
  case K:                                                                           \
    return real_step<K, Inverse, Boundary>(s, a, b, x, y)
      WTFFT_REAL_STEP(3);
      WTFFT_REAL_STEP(5);
      WTFFT_REAL_STEP(7);
      WTFFT_REAL_STEP(11);
      WTFFT_REAL_STEP(13);
#undef WTFFT_REAL_STEP
    }
  }
  // In reverse order the complex transform transposes each step.
  // Its small DFT is symmetric. The phase follows the butterfly.
  void real_run(const T *x, T *y) {
    Z *a = data.get(), *b = a + blocks + 4;
    if (inverse) {
      real_pass<true, true>(stages.back(), nullptr, a, x, nullptr);
      for (size_t t = stages.size() - 1; t > 0; t--) {
        real_pass<true, false>(stages[t - 1], a, b, nullptr, nullptr);
        std::swap(a, b);
      }
      real_start<true>(nullptr, y, a);
    } else {
      real_start<false>(x, nullptr, a);
      for (size_t t = 0; t + 1 < stages.size(); t++) {
        real_pass<false, false>(stages[t], a, b, nullptr, nullptr);
        std::swap(a, b);
      }
      real_pass<false, true>(stages.back(), a, nullptr, nullptr, y);
      y[1] = 0;
    }
  }

public:
  // The even-length real transform pairs frequency k with m-k.
  // Load both ends before storing either one for in-place execution.
  static int mirrored(const T *x, T *y, const T *w, int m, T factor) {
    int k = 1;
    for (; k + L - 1 <= m / 2; k += L) {
      const int hi = m - k - L + 1;
      Z p = load(x + 2 * k), q = load(x + 2 * hi);
      q = {reverse(q.x), -reverse(q.y)};
      Z u = p + q, v = (p - q) * load(w + 2 * k);
      put(y + 2 * k, (u + v) * factor, false);
      Z t = (u - v) * factor;
      put(y + 2 * hi, {reverse(t.x), -reverse(t.y)}, false);
    }
    return k;
  }
  Packet(int n, int sign, T scale, int first)
      : n(n), first(first), blocks((n / first) * ((kept(first) + L - 1) / L)),
        swap(!Real && sign < 0), inverse(sign > 0), scale(scale),
        data(new Z[2 * blocks + 4]) {
    if (first > 13)
      large = std::make_unique<packet::Odd<T>>(
          first, Real ? 1 : sign, (Real && inverse) ? scale : T(1), Real);
    else if (Real || first == 7 || first > 10)
      for (int k = 0; k < first; k++)
        first_roots[k] = Pair<T>::root(k, first);
    for (int w = first; w < n;) {
      const int r = next_radix(n / w);
      if (r > 13) {
        if (w * r != n || r > 61)
          throw std::invalid_argument("Unsupported final radix");
        int h = r / 2;
        last_roots.reserve(h * h);
        for (int j = 1; j <= h; j++)
          for (int k = 1; k <= h; k++)
            last_roots.push_back(Pair<T>::root(j * k, r));
      }
      stages.emplace_back(w, r, first, w * r == n);
      w *= r;
    }
  }
  void run(const T *x, T *y) override {
    if constexpr (Real)
      real_run(x, y);
    else
      complex_run(x, y);
  }
  const char *name() const noexcept override {
    return Real ? "simd128-dif-real" : "simd128";
  }

private:
  // Pair a remaining factor of two with an odd digit where possible.
  // On WebAssembly, prefer radix four to avoid spilling live vectors.
  static int next_radix(int m) {
#if defined(__wasm_simd128__)
    if (m % 4 == 0)
      return 4;
#endif
    const bool extra = __builtin_ctz(m) % 2;
    if (m % 6 == 0 && (extra || m % 36 == 0))
      return 6;
    if (m % 10 == 0 && (extra || m % 100 == 0))
      return 10;
    if (m % 8 == 0 && (extra || m % 64 == 0))
      return 8;
    for (int k : {3, 4, 5, 7, 11, 13})
      if (m % k == 0)
        return k;
    return m % 2 ? m : 2;
  }
  void complex_run(const T *x, T *y) {
    Z *a = data.get(), *b = a + blocks + 4;
    switch (first) {
    case 2:
      if constexpr (L == 2)
        start<2>(x, a);
      break;
    case 4:
#if defined(__SSE2__) && !defined(__wasm_simd128__)
      if constexpr (L == 4)
        four(x, a);
      else
#endif
        start<4>(x, a);
      break;
    case 6:
      start<6>(x, a);
      break;
    case 8:
      start<8>(x, a);
      break;
    case 10:
      start<10>(x, a);
      break;
    case 3:
      if constexpr (L == 2)
        start<3>(x, a);
      break;
    case 5:
      start<5>(x, a);
      break;
    case 7:
      start<7>(x, a);
      break;
    case 9:
      start<9>(x, a);
      break;
    case 11:
      start<11>(x, a);
      break;
    case 13:
      start<13>(x, a);
      break;
    default:
      odd_start<false>(x, nullptr, a);
    }
    for (size_t t = 0; t + 1 < stages.size(); t++) {
      pass<false>(stages[t], a, b, y);
      std::swap(a, b);
    }
    pass<true>(stages.back(), a, nullptr, y);
  }
};

// Once the small factors have been removed, at most two prime factors
// fit the bounds below. Use the smaller one for the final symmetric sum.
// The larger one has a dedicated first-stage kernel.
inline int outer_digit(int p) {
  constexpr int limit = packet::odd_limit;
  if (p < 17 * 17 || p > 61 * limit)
    return 0;
  for (int r = 17; r <= 61 && r <= p / r; r += 2)
    if (p % r == 0)
      return p / r <= limit ? r : 0;
  return 0;
}
template <class T> KernelPtr<T> packet_plan(int n, int sign, T scale) {
  constexpr int L = 16 / sizeof(T);
  if (n < 16)
    return {};
  int p = residual(n);
  if (p != 1) {
#ifdef WTFFT_HAVE_AVX2
    if (has_avx2())
      return {};
#endif
    if (p > packet::Odd<T>::limit) {
      if (int q = outer_digit(p))
        return std::make_unique<Packet<T, false>>(n, sign, scale, p / q);
      return {};
    }
    if (n == p && p > (sizeof(T) == 4 ? 71 : 59) && rader_eligible(p))
      return {};
    if (n == p)
      return std::make_unique<packet::Odd<T>>(n, sign, scale, false);
    return std::make_unique<Packet<T, false>>(n, sign, scale, p);
  }
  // Start on a full packet when possible. For odd lengths, favour
  // digits that leave as few duplicate lanes as possible.
  if constexpr (L == 2) {
    for (int r : {8, 4, 6, 10})
      if (n % r == 0 && n / r >= L)
        return std::make_unique<Packet<T>>(n, sign, scale, r);
  }
  for (int r : {L, 7, 11, 9, 5, 13, 3})
    if (r >= L && n % r == 0 && n / r >= L)
      return std::make_unique<Packet<T>>(n, sign, scale, r);
  return {};
}
template <class T> KernelPtr<T> packet_real(int n, int sign, T scale) {
  constexpr int L = 16 / sizeof(T);
  if (n < 15 || !(n & 1))
    return {};
  int p = residual(n);
  if (p != 1) {
#ifdef WTFFT_HAVE_AVX2
    if (has_avx2())
      return {};
#endif
    if (p > packet::Odd<T>::limit) {
      if (int q = outer_digit(p))
        return std::make_unique<Packet<T, true>>(n, sign, scale, p / q);
      return {};
    }
    if (n == p && p > 89 && sizeof(T) == 8 && rader_eligible(p))
      return {};
    if (n == p)
      return std::make_unique<packet::Odd<T>>(n, sign, scale, true);
    return std::make_unique<Packet<T, true>>(n, sign, scale, p);
  }
  for (int r : {7, 11, 13, 5, 3, 9})
    if ((r / 2 + 1) >= L && n % r == 0 && n / r >= L)
      return std::make_unique<Packet<T, true>>(n, sign, scale, r);
  return {};
}
} // namespace wtfft
