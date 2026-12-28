// CPython buffer protocol binding. No NumPy headers are needed at build time.
#define PY_SSIZE_T_CLEAN
#include "overlap.hpp"
#include "tensor.hpp"
#include "whatthefft.h"
#include <Python.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace {
constexpr char name[] = "whatthefft.plan";

struct Handle {
  wtfft_plan *plan;
  PyThread_type_lock lock;
  int rank;
  int shape[WTFFT_MAX_RANK];
  int itemsize;
  bool real_in, real_out;
  std::unique_ptr<double[]> row64;
  std::unique_ptr<float[]> row32;
  ~Handle() {
    if (lock)
      PyThread_free_lock(lock);
    wtfft_destroy(plan);
  }
};

void destroy(PyObject *capsule) {
  delete static_cast<Handle *>(PyCapsule_GetPointer(capsule, name));
}

template <bool Trig> PyObject *create(PyObject *, PyObject *args) {
  PyObject *shape;
  int kind, itemsize, sign;
  double scale;
  int orthogonalize = 0;
  if constexpr (Trig) {
    if (!PyArg_ParseTuple(args, "O!iiidi:create_r2r", &PyTuple_Type, &shape, &kind,
                          &itemsize, &sign, &scale, &orthogonalize))
      return nullptr;
  } else if (!PyArg_ParseTuple(args, "O!iiid:create", &PyTuple_Type, &shape, &kind,
                               &itemsize, &sign, &scale))
    return nullptr;
  auto rank = PyTuple_GET_SIZE(shape);
  if (rank < 1 || rank > WTFFT_MAX_RANK ||
      (Trig ? (kind < WTFFT_DCT_I || kind > WTFFT_DST_IV)
            : (kind < WTFFT_C2C || kind > WTFFT_R2H)) ||
      (itemsize != 4 && itemsize != 8)) {
    PyErr_SetString(PyExc_ValueError, "invalid FFT rank, precision or kind");
    return nullptr;
  }
  std::unique_ptr<Handle> h(new (std::nothrow) Handle{});
  if (!h)
    return PyErr_NoMemory();
  h->rank = int(rank);
  h->itemsize = itemsize;
  h->real_in = Trig || kind == WTFFT_R2C || kind == WTFFT_R2H;
  h->real_out = Trig || kind == WTFFT_C2R || kind == WTFFT_H2R;
  for (int i = 0; i < rank; i++) {
    long n = PyLong_AsLong(PyTuple_GET_ITEM(shape, i));
    if (PyErr_Occurred())
      return nullptr;
    if (n < 1 || n > WTFFT_MAX_LENGTH) {
      PyErr_SetString(PyExc_ValueError, "FFT length out of range");
      return nullptr;
    }
    h->shape[i] = int(n);
  }
  int error;
  Py_BEGIN_ALLOW_THREADS if constexpr (Trig) {
    wtfft_basis bases[WTFFT_MAX_RANK];
    std::fill_n(bases, h->rank, wtfft_basis(kind));
    h->plan =
        wtfft_create_r2r_nd(h->rank, h->shape, bases, wtfft_precision(itemsize),
                            sign, scale, orthogonalize);
  }
  else {
    h->plan = wtfft_create_nd(h->rank, h->shape, wtfft_kind(kind),
                              wtfft_precision(itemsize), sign, scale);
  }
  error = errno;
  Py_END_ALLOW_THREADS if (!h->plan) {
    if (error == ENOMEM)
      return PyErr_NoMemory();
    PyErr_SetString(PyExc_ValueError, "invalid FFT shape, direction or scale");
    return nullptr;
  }
  h->lock = PyThread_allocate_lock();
  if (!h->lock)
    return PyErr_NoMemory();
  auto result = PyCapsule_New(h.get(), name, destroy);
  if (result)
    h.release();
  return result;
}

struct View {
  Py_buffer buf{};
  ~View() {
    if (buf.obj)
      PyBuffer_Release(&buf);
  }
  bool get(PyObject *obj, const Handle &h, bool write) {
    int flags =
        PyBUF_FORMAT | (write ? PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE : PyBUF_STRIDES);
    if (PyObject_GetBuffer(obj, &buf, flags))
      return false;
    bool real = write ? h.real_out : h.real_in;
    bool compact = !real && (write ? h.real_in : h.real_out);
    const char *format = h.itemsize == 8 ? (real ? "d" : "Zd") : (real ? "f" : "Zf");
    if (!buf.format || std::strcmp(buf.format, format) ||
        buf.itemsize != h.itemsize * (real ? 1 : 2) || buf.ndim < h.rank ||
        !buf.shape || buf.len < 0) {
      PyErr_SetString(PyExc_ValueError, "wrong FFT buffer type or rank");
      return false;
    }
    for (int i = 0; i < h.rank; i++) {
      int n = h.shape[i];
      if (i == h.rank - 1 && compact)
        n = n / 2 + 1;
      if (buf.shape[buf.ndim - h.rank + i] != n) {
        PyErr_SetString(PyExc_ValueError, "buffer does not match planned shape");
        return false;
      }
    }
    return true;
  }
};

// A sliding-window view or the real part of a complex array can have
// non-unit strides. Gather at most one group into reusable scratch so
// strided real inputs also reach the batched kernel.
template <class T>
int strided(Handle &h, const Py_buffer &x, const Py_buffer &y, size_t rows,
            std::unique_ptr<T[]> &scratch) {
  const auto stride = x.strides[x.ndim - 1];
  const auto step = x.ndim == 1 ? 0 : x.strides[0];
  const auto n = x.shape[x.ndim - 1];
  const size_t dx = wtfft_input_bytes(h.plan), dy = wtfft_output_bytes(h.plan);
  const size_t width = wtfft_batch_width(h.plan);
  if (stride == x.itemsize && step >= 0)
    return wtfft_many_strided(h.plan, x.buf, y.buf, rows, size_t(step), dy);
  bool copy = stride != x.itemsize || (width > 1 && rows >= width);
  if (copy && !scratch) {
    scratch.reset(new (std::nothrow) T[width * dx / sizeof(T)]);
    if (!scratch)
      return ENOMEM;
  }
  for (size_t i = 0; i < rows;) {
    const char *p = static_cast<const char *>(x.buf) + Py_ssize_t(i) * step;
    const void *row = p;
    const size_t count = copy ? std::min(width, rows - i) : 1;
    if (copy) {
      for (size_t j = 0; j < count; j++) {
        T *a = scratch.get() + j * dx / sizeof(T);
        const char *q = p + Py_ssize_t(j) * step;
        if (stride == x.itemsize) {
          std::memcpy(a, q, dx);
        } else if (h.real_in && stride == Py_ssize_t(2 * sizeof(T))) {
          for (Py_ssize_t k = 0; k < n; k++)
            std::memcpy(a + k, q + 2 * k * sizeof(T), sizeof(T));
        } else if (h.real_in) {
          for (Py_ssize_t k = 0; k < n; k++)
            std::memcpy(a + k, q + k * stride, sizeof(T));
        } else {
          for (Py_ssize_t k = 0; k < n; k++)
            std::memcpy(a + 2 * k, q + k * stride, 2 * sizeof(T));
        }
      }
      row = scratch.get();
    }
    int err = wtfft_many(h.plan, row, static_cast<char *>(y.buf) + i * dy, count);
    if (err)
      return err;
    i += count;
  }
  return 0;
}
bool possible_overlap(const Py_buffer &x, const Py_buffer &y) {
  auto low = reinterpret_cast<std::uintptr_t>(x.buf), high = low + x.itemsize;
  for (int i = 0; i < x.ndim; i++) {
    auto offset = std::uintptr_t(x.shape[i] - 1) * std::uintptr_t(x.strides[i]);
    if (x.strides[i] < 0)
      low += offset;
    else
      high += offset;
  }
  auto dest = reinterpret_cast<std::uintptr_t>(y.buf);
  return dest < high && low < dest + size_t(y.len);
}

PyObject *execute(PyObject *, PyObject *args) {
  PyObject *capsule, *src, *dst;
  if (!PyArg_ParseTuple(args, "OOO:execute", &capsule, &src, &dst))
    return nullptr;
  auto h = static_cast<Handle *>(PyCapsule_GetPointer(capsule, name));
  if (!h)
    return nullptr;
  View x, y;
  if (!x.get(src, *h, false) || !y.get(dst, *h, true))
    return nullptr;
  auto dx = wtfft_input_bytes(h->plan), dy = wtfft_output_bytes(h->plan);
  size_t count = size_t(x.buf.len) / dx;
  if (size_t(x.buf.len) % dx || size_t(y.buf.len) % dy ||
      size_t(y.buf.len) / dy != count || (count && x.buf.buf == y.buf.buf)) {
    PyErr_SetString(PyExc_ValueError,
                    "use separate buffers with the same batch count");
    return nullptr;
  }
  bool gather = count && !PyBuffer_IsContiguous(&x.buf, 'C');
  if (gather && (h->rank != 1 || x.buf.ndim > 2 || !x.buf.strides ||
                 possible_overlap(x.buf, y.buf))) {
    PyErr_SetString(PyExc_ValueError, "invalid or overlapping strided input");
    return nullptr;
  }
  // The args tuple owns the capsule until both buffers are released.
  // Wait without the GIL so an in-flight call can finish on another thread.
  int error;
  Py_BEGIN_ALLOW_THREADS PyThread_acquire_lock(h->lock, WAIT_LOCK);
  if (!gather)
    error = wtfft_many(h->plan, x.buf.buf, y.buf.buf, count);
  else if (h->itemsize == 8)
    error = strided(*h, x.buf, y.buf, count, h->row64);
  else
    error = strided(*h, x.buf, y.buf, count, h->row32);
  PyThread_release_lock(h->lock);
  Py_END_ALLOW_THREADS if (error == ENOMEM) return PyErr_NoMemory();
  if (error) {
    PyErr_SetString(PyExc_ValueError, "buffers overlap or lack scalar alignment");
    return nullptr;
  }
  Py_RETURN_NONE;
}
PyObject *backend(PyObject *, PyObject *capsule) {
  auto h = static_cast<Handle *>(PyCapsule_GetPointer(capsule, name));
  return h ? PyUnicode_FromString(wtfft_backend(h->plan)) : nullptr;
}

PyObject *batch_width(PyObject *, PyObject *capsule) {
  auto h = static_cast<Handle *>(PyCapsule_GetPointer(capsule, name));
  return h ? PyLong_FromSize_t(wtfft_batch_width(h->plan)) : nullptr;
}
PyMethodDef methods[] = {
    {"overlap", audio::overlap, METH_VARARGS,
     "Synthesize real frames with a shared window."},
    {"tensor_pool", tensor::create, METH_NOARGS, "Create a CPU tensor plan cache."},
    {"execute_tensor", tensor::execute, METH_VARARGS,
     "Return a fresh CPU tensor for a contiguous DLPack input."},
    {"batch_width", batch_width, METH_O, "Preferred number of independent rows."},
    {"create_r2r", create<true>, METH_VARARGS,
     "Create a cosine or sine transform plan."},
    {"create", create<false>, METH_VARARGS, "Create a native CPU FFT plan."},
    {"execute", execute, METH_VARARGS, "Transform consecutive arrays."},
    {"backend", backend, METH_O, "Report active kernel family."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT,
                      "_core",
                      nullptr,
                      -1,
                      methods,
                      nullptr,
                      nullptr,
                      nullptr,
                      nullptr};
} // namespace
PyMODINIT_FUNC PyInit__core() {
  return PyModule_Create(&module);
}
