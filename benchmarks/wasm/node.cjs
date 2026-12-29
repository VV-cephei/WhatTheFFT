// Run inside the private build directory. Each engine owns its plan and memory.
const fs = require("node:fs");
const { WASI } = require("node:wasi");
const table = ["whatthefft", "measure", "estimate", "pocketfft"];
if (process.argv.includes("--baseline")) table.push("baseline");
const mods = table.map((name) => {
  const wasi = new WASI({ version: "preview1" });
  const instance = new WebAssembly.Instance(
    new WebAssembly.Module(fs.readFileSync(name + ".wasm")),
    wasi.getImportObject(),
  );
  wasi.initialize(instance);
  return instance.exports;
});
const rounds = Number(process.env.ITERS || 40);
const rate = Number(process.env.WORK || 146000);
let rand = Number(process.env.SEED || 345123);
if (!Number.isSafeInteger(rounds) || rounds < 2 || rounds % 2 !== 0)
  throw new Error("ITERS must be an even integer of at least two");
if (!Number.isSafeInteger(rate) || rate <= 0 || rate > 16000000)
  throw new Error("WORK must be an integer in [1, 16000000]");
const random = () =>
  ((rand = (Math.imul(rand, 1664525) + 1013904223) >>> 0) >>> 8) / 16777216;

function bench(op, n) {
  if (
    !/^i?(c64|c128|r32|r64)$/.test(op) ||
    !Number.isInteger(n) ||
    n < 16 ||
    n > 65536
  )
    throw new Error("Unsupported case");
  const p = op.includes("c64") || op.includes("r32") ? 4 : 8;
  const sign = op.startsWith("i") ? 1 : -1;
  const kind = op.includes("c") ? 0 : sign === 1 ? 2 : 1;
  const reps = Math.max(1, Math.floor(rate / n));
  const results = mods.map((m) => {
    if (m.setup(n, kind, p, sign) < 0) throw new Error("Planning failed");
    return m.loops(reps);
  });
  const tolerance = (p === 4 ? 5e-5 : 1e-12) * Math.sqrt(n);
  if (!results.every((x) => x > -1e29 && Math.abs(x - results[0]) <= tolerance))
    throw new Error("Inconsistent output for " + op + " " + n);
  const order = mods.map((_, i) => i);
  const lines = [];
  for (let block = -4; block < rounds; block++) {
    if (block % 2 === 0) {
      for (let k = order.length - 1; k > 0; k--) {
        const a = Math.floor(random() * (k + 1));
        [order[k], order[a]] = [order[a], order[k]];
      }
    } else order.reverse();
    const elapsed = [];
    for (const i of order) {
      const start = process.hrtime.bigint();
      const value = mods[i].loops(reps);
      elapsed[i] = Number(process.hrtime.bigint() - start);
      if (!(Math.abs(value - results[i]) <= tolerance))
        throw new Error("Execution failed");
    }
    if (block >= 0)
      lines.push([op, n, block, reps, order.join(""), ...elapsed].join(","));
  }
  console.log(lines.join("\n"));
}
console.log(
  ["op", "n", "block", "reps", "order", ...table.map((v) => v + "_ns")].join(
    ",",
  ),
);
for (const line of fs.readFileSync(0, "utf8").trim().split("\n")) {
  const [op, n] = line.split(/\s+/);
  bench(op, +n);
}
