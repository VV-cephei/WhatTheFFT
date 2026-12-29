import whatthefft from "./whatthefft.wasm";
import pocketfft from "./pocketfft.wasm";
import estimate from "./estimate.wasm";
const lib = [whatthefft, pocketfft, estimate].map((mod) => {
  // Only FFTW_ESTIMATE queries the clock, during planning. Worker clocks
  // are constant during a call. Timing is done outside the worker.
  const wasi_snapshot_preview1 = {
    clock_time_get(id, precision, ptr) {
      const view = new DataView(e.memory.buffer);
      view.setBigUint64(ptr, BigInt(Date.now()) * 1000000n, true);
      return 0;
    },
    fd_close: () => 8,
    fd_seek: () => 8,
    fd_write: () => 8,
  };
  const e = new WebAssembly.Instance(mod, { wasi_snapshot_preview1 }).exports;
  e._initialize();
  return e;
});
let isolate;
export default {
  fetch(req) {
    const arg = new URL(req.url).searchParams;
    const id = Number(arg.get("id")) | 0,
      v = Number(arg.get("v")) | 0,
      n = Number(arg.get("n")) | 0,
      kind = Number(arg.get("kind")) | 0,
      prec = Number(arg.get("p")) | 0,
      sign = Number(arg.get("sign")) | 0,
      repeats = Number(arg.get("reps")) | 0;
    if (
      n < 16 ||
      n > 65536 ||
      repeats < 1 ||
      repeats * n > 1600000 ||
      ![0, 1, 2].includes(v) ||
      ![4, 8].includes(prec) ||
      ![-1, 1].includes(sign) ||
      (kind === 1 && sign !== -1) ||
      (kind === 2 && sign !== 1) ||
      ![0, 1, 2].includes(kind)
    )
      return Response.json({ error: 1 });
    if (isolate === undefined) isolate = Math.floor(Math.random() * 65536);
    console.log("bench" + id);
    const changed = lib[v].setup(n, kind, prec, sign);
    if (changed < 0) return Response.json({ error: changed });
    let value = lib[v].loops(repeats);
    return Response.json({ id, changed, value, colo: req.cf.colo, isolate });
  },
};
