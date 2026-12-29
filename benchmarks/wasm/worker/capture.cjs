// Wrangler 4.177.0's preview log renderer receives server CPU time. Record
// only our numerical request labels and timing fields, never HTTP details.
const fs = require("node:fs");
const Module = require("node:module");
const compile = Module.prototype._compile;
const trace = process.env.TRACE_FILE;
if (!trace) throw new Error("TRACE_FILE must name a private file");
globalThis.recordFFTDuration = (event) => {
  const label = event.logs?.[0]?.message?.find(
    (x) => typeof x === "string" && /^bench[0-9]+$/.test(x),
  );
  if (!label || !Number.isFinite(event.cpuTime)) return;
  const row = { label, outcome: event.outcome, cpuTime: event.cpuTime };
  fs.appendFileSync(trace, JSON.stringify(row) + "\n", { mode: 0o600 });
};
Module.prototype._compile = function (source, file, ...args) {
  if (file.endsWith("/wrangler-dist/cli.js")) {
    let count = 0;
    source = source.replace(
      /(function realishPrintLogs(?:\$1)?\(data\) \{\s*const eventMessage = JSON.parse\(data.toString\(\)\);)/g,
      (_, g) => {
        count++;
        return g + " globalThis.recordFFTDuration(eventMessage);";
      },
    );
    if (!count)
      throw new Error("Unsupported Wrangler log format. Use Wrangler 4.177.0");
  }
  return compile.call(this, source, file, ...args);
};
