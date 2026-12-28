#pragma once
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace audio {
struct Array {
  Py_buffer b{};
  ~Array() {
    if (b.obj)
      PyBuffer_Release(&b);
  }
  bool get(PyObject *x, bool write = false) {
    return PyObject_GetBuffer(x, &b,
                              PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                                  (write ? PyBUF_WRITABLE : 0)) == 0;
  }
  bool typed(int bytes) const {
    return b.format && b.shape && b.itemsize == bytes && b.len >= 0 &&
           std::strcmp(b.format, bytes == 4 ? "f" : "d") == 0 &&
           reinterpret_cast<uintptr_t>(b.buf) % bytes == 0;
  }
  bool overlaps(const Array &other) const {
    auto a = reinterpret_cast<uintptr_t>(b.buf);
    auto p = reinterpret_cast<uintptr_t>(other.b.buf);
    return a < p ? p - a < size_t(b.len) : a - p < size_t(other.b.len);
  }
};

// Real synthesis with a shared window. Accumulate frames in time order,
// avoiding a full windowed copy, a transpose and a second frame matrix
// for the overlap envelope. Only the returned interval needs coverage.
template <class T>
int synthesize(const T *frames, const T *window, T *out, size_t batch, size_t count,
               size_t n, size_t hop, size_t start, size_t length) {
  std::unique_ptr<T[]> storage(new (std::nothrow) T[length]());
  if (!storage)
    return -1;
  T *envelope = storage.get();
  std::fill_n(out, batch * length, T(0));
  size_t last = start + length;
  for (size_t j = 0; j < count; j++) {
    size_t t = j * hop;
    if (t >= last)
      break;
    size_t first = std::max(t, start);
    size_t end = std::min(t + n, last);
    if (end <= first)
      continue;
    size_t width = end - first;
    auto w = window + (first - t);
    auto env = envelope + (first - start);
    for (size_t i = 0; i < width; i++)
      env[i] += w[i] * w[i];
    for (size_t a = 0; a < batch; a++) {
      auto x = frames + (a * count + j) * n + (first - t);
      auto y = out + a * length + (first - start);
      for (size_t i = 0; i < width; i++)
        y[i] += x[i] * w[i];
    }
  }
  for (size_t j = 0; j < length; j++)
    if (envelope[j] < T(1e-11))
      return 1;
  for (size_t a = 0; a < batch; a++) {
    auto y = out + a * length;
    for (size_t j = 0; j < length; j++)
      y[j] /= envelope[j];
  }
  return 0;
}
inline PyObject *overlap(PyObject *, PyObject *args) {
  PyObject *x, *w, *y;
  Py_ssize_t hop, start;
  if (!PyArg_ParseTuple(args, "OOOnn:overlap", &x, &w, &y, &hop, &start))
    return nullptr;
  Array frames, window, out;
  if (!frames.get(x) || !window.get(w) || !out.get(y, true))
    return nullptr;
  auto bytes = frames.b.itemsize;
  auto rank = frames.b.ndim;
  auto f = frames.b.shape;
  bool ok = (bytes == 4 || bytes == 8) && frames.typed(int(bytes)) &&
            window.typed(int(bytes)) && out.typed(int(bytes)) &&
            (rank == 2 || rank == 3) && window.b.ndim == 1 &&
            out.b.ndim == rank - 1 && !frames.overlaps(out) &&
            !window.overlaps(out) && start >= 0 && hop > 0;
  if (!ok) {
    PyErr_SetString(PyExc_ValueError, "invalid overlap-add buffers");
    return nullptr;
  }
  auto n = f[rank - 1], count = f[rank - 2], batch = rank == 2 ? 1 : f[0],
       length = out.b.shape[rank - 2];
  if (n <= 0 || count <= 0 || batch <= 0 || length <= 0 || hop > n ||
      window.b.shape[0] != n || (rank == 3 && out.b.shape[0] != batch) ||
      n > PY_SSIZE_T_MAX / bytes / count / batch ||
      length > PY_SSIZE_T_MAX / bytes / batch ||
      frames.b.len != n * bytes * count * batch || window.b.len != n * bytes ||
      out.b.len != length * bytes * batch ||
      (count - 1) * hop + n - length < start) {
    PyErr_SetString(PyExc_ValueError, "overlap-add shape or interval mismatch");
    return nullptr;
  }
  int result;
  Py_BEGIN_ALLOW_THREADS if (bytes == 4) result = synthesize(
      static_cast<const float *>(frames.b.buf),
      static_cast<const float *>(window.b.buf), static_cast<float *>(out.b.buf),
      batch, count, n, hop, start, length);
  else result = synthesize(static_cast<const double *>(frames.b.buf),
                           static_cast<const double *>(window.b.buf),
                           static_cast<double *>(out.b.buf), batch, count, n, hop,
                           start, length);
  Py_END_ALLOW_THREADS if (result < 0) return PyErr_NoMemory();
  if (result) {
    PyErr_SetString(PyExc_RuntimeError, "window overlap add condition failed");
    return nullptr;
  }
  Py_RETURN_NONE;
}
} // namespace audio
