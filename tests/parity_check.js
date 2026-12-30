// Checks that the browser scorer (docs/scorer.js) matches the Python model.
//   node tests/parity_check.js
// tests/parity_cases.json holds raw customers plus the probability Python predicted.

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const docs = path.join(__dirname, "..", "docs");
const MODEL = vm.runInNewContext(fs.readFileSync(path.join(docs, "model.js"), "utf8") + "; MODEL");
const { predict } = require(path.join(docs, "scorer.js"));
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "parity_cases.json"), "utf8"));

let worst = 0;
for (const { c, p } of cases) worst = Math.max(worst, Math.abs(predict(MODEL, c) - p));
console.log(`${cases.length} customers, largest difference vs Python: ${worst.toExponential(2)}`);
process.exit(worst < 1e-4 ? 0 : 1);
