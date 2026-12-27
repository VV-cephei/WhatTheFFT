// Link Blender's actual simulation code, with a synchronous one-worker
// scheduler for the isolated benchmark. No GUI, rendering or mesh update.
#include "../probe.hpp"
#include "ocean.cc"
#include <memory>
#include <random>

namespace blender {
struct TaskPool {
  void *userdata;
};
TaskPool *BLI_task_pool_create(void *data, eTaskPriority) {
  return new TaskPool{data};
}
void BLI_task_pool_free(TaskPool *pool) {
  delete pool;
}
void BLI_task_pool_push(TaskPool *pool, TaskRunFunction fn, void *data,
                        bool free_data, TaskFreeFunction cleanup) {
  if (free_data || cleanup)
    throw std::runtime_error("unexpected scheduling policy");
  fn(pool, data);
}
void BLI_task_pool_work_and_wait(TaskPool *) {}
void *BLI_task_pool_user_data(TaskPool *p) {
  return p->userdata;
}
void BLI_task_parallel_range(int start, int stop, void *data,
                             TaskParallelRangeFunc fn,
                             const TaskParallelSettings *) {
  for (int i = start; i < stop; ++i)
    fn(data, i, nullptr);
}
void BLI_rw_mutex_lock(ThreadRWMutex *, int) {}
void BLI_rw_mutex_unlock(ThreadRWMutex *) {}
} // namespace blender

namespace {
using namespace blender;
struct Field {
  std::unique_ptr<fftw_complex[]> in;
  std::unique_ptr<double[]> out;
  fftw_plan plan = nullptr;
  void setup(int n, fftw_complex *&x, double *&y, fftw_plan &p) {
    in.reset(new fftw_complex[n * (n / 2 + 1)]);
    out.reset(new double[n * n]);
    x = in.get();
    y = out.get();
    p = plan = fftw_plan_dft_c2r_2d(n, n, x, y, FFTW_ESTIMATE);
    if (!plan)
      throw std::runtime_error("plan failed");
  }
  ~Field() {
    if (plan)
      fftw_destroy_plan(plan);
  }
};

void sample(int n) {
  Ocean o{};
  o._M = o._N = n;
  o._depth = 12;
  o.normalize_factor = 1.0f / n;
  o._do_disp_y = 1;
  std::mt19937 rng(31);
  std::uniform_real_distribution<float> draw(-1, 1);
  int size = n * n, bins = n * (n / 2 + 1);
  auto a = std::make_unique<fftw_complex[]>(size);
  auto b = std::make_unique<fftw_complex[]>(size);
  auto ht = std::make_unique<fftw_complex[]>(bins);
  o._h0 = a.get();
  o._h0_minus = b.get();
  o._htilda = ht.get();
  std::vector<float> wave(n), mag(bins);
  o._kx = o._kz = wave.data();
  o._k = mag.data();
  for (int i = 0; i < n; i++)
    wave[i] = 0.07f * (i <= n / 2 ? i : i - n);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      float w = std::sqrt(wave[i] * wave[i] + wave[j] * wave[j]);
      if (j <= n / 2)
        mag[i * (n / 2 + 1) + j] = w;
      a[i * n + j][0] = draw(rng) / (1 + w * w);
      a[i * n + j][1] = draw(rng) / (1 + w * w);
      int partner = ((n - i) % n) * n + (n - j) % n;
      b[partner][0] = a[i * n + j][0];
      b[partner][1] = a[i * n + j][1];
    }
  Field fields[8];
  fields[0].setup(n, o._fft_in, o._disp_y, o._disp_y_plan);
  auto simulate = [&] { BKE_ocean_simulate(&o, 1.2f, 0.7f, 0.8f); };
  simulate();
  probe::capture(o._disp_y, size);
  int rounds = n <= 256 ? 15 : n <= 1024 ? 9 : 5;
  // C2R may destroy its input. Restore the spectrum before each timer.
  std::vector<double> times;
  for (int k = -2; k < rounds; k++) {
    for (int j = 0; j < bins; j++) {
      o._fft_in[j][0] = ht[j][0];
      o._fft_in[j][1] = ht[j][1];
    }
    auto start = std::chrono::steady_clock::now();
    fftw_execute(o._disp_y_plan);
    auto stop = std::chrono::steady_clock::now();
    if (k >= 0)
      times.push_back(
          std::chrono::duration<double, std::nano>(stop - start).count());
  }
  probe::capture(o._disp_y, size);
  std::sort(times.begin(), times.end());
  std::printf("c2r,%d,%.3f\n", n, times[times.size() / 2]);
  std::printf("height,%d,%.3f\n", n, probe::median_ns(simulate, 1, rounds));

  fields[1].setup(n, o._fft_in_x, o._disp_x, o._disp_x_plan);
  fields[2].setup(n, o._fft_in_z, o._disp_z, o._disp_z_plan);
  fields[3].setup(n, o._fft_in_nx, o._N_x, o._N_x_plan);
  fields[4].setup(n, o._fft_in_nz, o._N_z, o._N_z_plan);
  fields[5].setup(n, o._fft_in_jxx, o._Jxx, o._Jxx_plan);
  fields[6].setup(n, o._fft_in_jzz, o._Jzz, o._Jzz_plan);
  fields[7].setup(n, o._fft_in_jxz, o._Jxz, o._Jxz_plan);
  o._do_chop = o._do_jacobian = o._do_normals = 1;
  std::printf("all-fields,%d,%.3f\n", n, probe::median_ns(simulate, 1, rounds));
  for (auto &f : fields)
    probe::capture(f.out.get(), size);
  std::fflush(stdout);
}
} // namespace
int main() {
  std::puts("task,n,median_ns");
  auto lengths = probe::extra_lengths();
  if (lengths.empty())
    lengths = {64, 128, 256, 480, 512, 1024, 2048};
  for (int n : lengths)
    sample(n);
}
