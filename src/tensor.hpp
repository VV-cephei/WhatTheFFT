#pragma once
// CPU interchange for ordinary contiguous, unscaled-input FFT calls.
// The unversioned DLPack "dltensor" capsule carries a managed tensor.
// Its public layout is defined at https://dmlc.github.io/dlpack/latest/c_api.html
// No framework C++ headers or binary dependencies are needed.
#include "whatthefft.h"
#include <Python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string_view>

namespace tensor {
struct Device {
  int32_t type, id;
};
struct Type {
  uint8_t code, bits;
  uint16_t lanes;
};
struct View {
  void *data;
  Device device;
  int32_t rank;
  Type type;
  int64_t *shape, *strides;
  uint64_t offset;
};
struct Managed {
  View view;
  void *context;
  void (*destroy)(Managed *);
};
constexpr int max_dims = 64;
constexpr int cpu = 1, floating = 2, complex_float = 5;
struct Output {
  Managed managed;
  int64_t shape[max_dims];
  static void release(Managed *m) {
    ::operator delete[](m->view.data, std::align_val_t(64));
    delete static_cast<Output *>(m->context);
  }
};
inline void dispose(PyObject *p) {
  // Ownership passes to the consumer when it renames the capsule.
  if (PyCapsule_IsValid(p, "dltensor")) {
    auto m = static_cast<Managed *>(PyCapsule_GetPointer(p, "dltensor"));
    m->destroy(m);
  }
}

struct Slot {
  std::unique_ptr<wtfft_plan, decltype(&wtfft_destroy)> plan{nullptr, wtfft_destroy};
  int rank = 0, precision = 0, sign = 0;
  double scale = 1;
  wtfft_kind kind = WTFFT_C2C;
  int sizes[WTFFT_MAX_RANK];
};
struct Pool {
  std::array<Slot, 4> slots;
  size_t next = 0;
  bool busy = false;
  wtfft_plan *find(int rank, int *sizes, int bytes, int sign, wtfft_kind kind,
                   double scale) {
    for (auto &v : slots) {
      if (v.rank == rank && v.precision == bytes && v.sign == sign &&
          v.kind == kind && v.scale == scale &&
          std::equal(sizes, sizes + rank, v.sizes))
        return v.plan.get();
    }
    auto &v = slots[next++ % slots.size()];
    v.plan.reset(
        wtfft_create_nd(rank, sizes, kind, wtfft_precision(bytes), sign, scale));
    v.rank = v.plan ? rank : 0;
    v.precision = bytes;
    v.kind = kind;
    v.scale = scale;
    v.sign = sign;
    std::copy_n(sizes, rank, v.sizes);
    return v.plan.get();
  }
};
constexpr char pool_name[] = "whatthefft.cpu_plans";
inline void free_pool(PyObject *p) {
  delete static_cast<Pool *>(PyCapsule_GetPointer(p, pool_name));
}
inline PyObject *create(PyObject *, PyObject *) {
  auto pool = new (std::nothrow) Pool;
  if (!pool)
    return PyErr_NoMemory();
  auto result = PyCapsule_New(pool, pool_name, free_pool);
  if (!result)
    delete pool;
  return result;
}

// Only built-in containers and integers are read while the tensor's
// buffers are borrowed. Other arguments go through the general adapter.
inline Py_ssize_t count(PyObject *v) {
  if (PyTuple_Check(v))
    return PyTuple_GET_SIZE(v);
  if (PyList_Check(v))
    return PyList_GET_SIZE(v);
  return PyLong_CheckExact(v) ? 1 : -1;
}
inline PyObject *item(PyObject *v, int i) {
  if (PyTuple_Check(v))
    return PyTuple_GET_ITEM(v, i);
  if (PyList_Check(v))
    return PyList_GET_ITEM(v, i);
  return v;
}

inline PyObject *execute(PyObject *, PyObject *args) {
  PyObject *holder, *src, *args_in, *kwargs;
  const char *op;
  if (!PyArg_ParseTuple(args, "OOsO!O:execute_tensor", &holder, &src, &op,
                        &PyTuple_Type, &args_in, &kwargs))
    return nullptr;
  auto pool = static_cast<Pool *>(PyCapsule_GetPointer(holder, pool_name));
  if (!pool)
    return nullptr;
  // Borrow the exporter for the duration of this call. Its capsule stays
  // alive in args until after the GIL has been reacquired.
  if (pool->busy || !PyCapsule_IsValid(src, "dltensor"))
    Py_RETURN_NOTIMPLEMENTED;
  View view;
  std::memcpy(&view, PyCapsule_GetPointer(src, "dltensor"), sizeof(view));
  if (view.device.type != cpu || view.rank < 1 || view.rank > max_dims ||
      !view.shape || !view.data || view.offset != 0 || view.type.lanes != 1)
    Py_RETURN_NOTIMPLEMENTED;
  std::string_view name(op);
  if (name.empty())
    Py_RETURN_NOTIMPLEMENTED;
  const bool two = name.back() == '2', many = two || name.back() == 'n';
  PyObject *sizes = Py_None, *axes = Py_None, *norm = Py_None;
  if (kwargs != Py_None && !PyDict_Check(kwargs))
    Py_RETURN_NOTIMPLEMENTED;
  if ((kwargs == Py_None || PyDict_Size(kwargs) == 0) &&
      PyTuple_GET_SIZE(args_in) >= 1 && PyTuple_GET_SIZE(args_in) <= 2) {
    if (PyTuple_GET_SIZE(args_in) == 2)
      sizes = PyTuple_GET_ITEM(args_in, 1);
  } else {
    static const char *one_keys[] = {"input", "n", "dim", "norm", "out", nullptr};
    static const char *nd_keys[] = {"input", "s", "dim", "norm", "out", nullptr};
    PyObject *input, *out = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args_in, kwargs == Py_None ? nullptr : kwargs,
                                     "O|OOO$O:fft",
                                     const_cast<char **>(many ? nd_keys : one_keys),
                                     &input, &sizes, &axes, &norm, &out))
      return nullptr;
    if (out != Py_None)
      Py_RETURN_NOTIMPLEMENTED;
  }
  int rank = 1;
  if (many) {
    auto k = axes != Py_None    ? count(axes)
             : two              ? 2
             : sizes != Py_None ? count(sizes)
                                : view.rank;
    if (k < 1 || k > WTFFT_MAX_RANK || k > view.rank ||
        (sizes != Py_None && count(sizes) != k))
      Py_RETURN_NOTIMPLEMENTED;
    rank = int(k);
    name.remove_suffix(1);
  } else if ((sizes != Py_None && !PyLong_CheckExact(sizes)) ||
             (axes != Py_None && !PyLong_CheckExact(axes)))
    Py_RETURN_NOTIMPLEMENTED;
  if (axes != Py_None) {
    for (int i = 0; i < rank; ++i) {
      auto a = item(axes, i);
      if (!PyLong_CheckExact(a))
        Py_RETURN_NOTIMPLEMENTED;
      long d = PyLong_AsLong(a);
      if (d == -1 && PyErr_Occurred())
        return nullptr;
      if (d != i - rank && d != view.rank + i - rank)
        Py_RETURN_NOTIMPLEMENTED;
    }
  }
  wtfft_kind kind;
  if (name == "fft" || name == "ifft")
    kind = WTFFT_C2C;
  else if (name == "rfft")
    kind = WTFFT_R2C;
  else if (name == "irfft")
    kind = WTFFT_C2R;
  else if (name == "hfft")
    kind = WTFFT_H2R;
  else if (name == "ihfft")
    kind = WTFFT_R2H;
  else
    Py_RETURN_NOTIMPLEMENTED;
  int sign = name.front() == 'i' ? 1 : -1;
  bool real_in = kind == WTFFT_R2C || kind == WTFFT_R2H;
  bool real_out = kind == WTFFT_C2R || kind == WTFFT_H2R;
  if (view.type.code != (real_in ? floating : complex_float))
    Py_RETURN_NOTIMPLEMENTED;
  int bytes = view.type.bits / (real_in ? 8 : 16);
  if ((bytes != 4 && bytes != 8) || reinterpret_cast<uintptr_t>(view.data) % bytes ||
      view.type.bits != bytes * (real_in ? 8 : 16))
    Py_RETURN_NOTIMPLEMENTED;

  size_t elements = 1, batch = 1, total = 1;
  int dims[WTFFT_MAX_RANK];
  for (int i = view.rank - 1; i >= 0; i--) {
    int64_t n = view.shape[i];
    if (n < 1 || (view.strides && n > 1 && view.strides[i] != int64_t(elements)) ||
        uint64_t(n) > size_t(PTRDIFF_MAX) / elements)
      Py_RETURN_NOTIMPLEMENTED;
    elements *= size_t(n);
    int d = i - (view.rank - rank);
    if (d < 0) {
      batch *= size_t(n);
      continue;
    }
    if (n > WTFFT_MAX_LENGTH)
      Py_RETURN_NOTIMPLEMENTED;
    bool compact = real_out && d == rank - 1;
    long full = compact ? 2 * long(n - 1) : long(n);
    if (sizes != Py_None) {
      PyObject *v = item(sizes, d);
      if (!PyLong_CheckExact(v))
        Py_RETURN_NOTIMPLEMENTED;
      long requested = PyLong_AsLong(v);
      if (requested == -1 && PyErr_Occurred())
        return nullptr;
      if (!many || requested != -1)
        full = requested;
    }
    if (full <= 0 || full > WTFFT_MAX_LENGTH ||
        (compact ? full / 2 + 1 : full) != n || size_t(full) > (1u << 20) / total)
      Py_RETURN_NOTIMPLEMENTED;
    dims[d] = int(full);
    total *= size_t(full);
  }
  size_t items = real_in ? total / dims[rank - 1] * (dims[rank - 1] / 2 + 1) : total;
  size_t width = bytes * (real_out ? 1 : 2);
  if (batch > size_t(PTRDIFF_MAX) / (items * width))
    Py_RETURN_NOTIMPLEMENTED;
  double scale = sign == 1 ? 1.0 / total : 1.0;
  if (norm != Py_None) {
    if (!PyUnicode_CheckExact(norm))
      Py_RETURN_NOTIMPLEMENTED;
    if (PyUnicode_CompareWithASCIIString(norm, "ortho") == 0)
      scale = 1.0 / std::sqrt(double(total));
    else if (PyUnicode_CompareWithASCIIString(norm, "forward") == 0)
      scale = sign == 1 ? 1.0 : 1.0 / total;
    else if (PyUnicode_CompareWithASCIIString(norm, "backward") != 0)
      Py_RETURN_NOTIMPLEMENTED;
  }
  auto result = new (std::nothrow) Output;
  if (!result)
    return PyErr_NoMemory();
  auto data =
      ::operator new[](items * width * batch, std::align_val_t(64), std::nothrow);
  if (!data) {
    delete result;
    return PyErr_NoMemory();
  }
  std::copy_n(view.shape, view.rank, result->shape);
  result->shape[view.rank - 1] = real_in ? dims[rank - 1] / 2 + 1 : dims[rank - 1];
  Type type{uint8_t(real_out ? floating : complex_float), uint8_t(width * 8), 1};
  result->managed = {{data, {cpu, 0}, view.rank, type, result->shape, nullptr, 0},
                     result,
                     Output::release};
  // A concurrent call uses the generic adapter if
  // this pool is busy. The GIL protects the transitions of that flag.
  pool->busy = true;
  int status;
  Py_BEGIN_ALLOW_THREADS auto plan =
      pool->find(rank, dims, bytes, sign, kind, scale);
  status = plan ? wtfft_many(plan, view.data, data, batch) : -1;
  Py_END_ALLOW_THREADS pool->busy = false;
  if (status) {
    Output::release(&result->managed);
    if (status < 0)
      return PyErr_NoMemory();
    Py_RETURN_NOTIMPLEMENTED;
  }
  auto out = PyCapsule_New(&result->managed, "dltensor", dispose);
  if (!out)
    Output::release(&result->managed);
  return out;
}
} // namespace tensor
