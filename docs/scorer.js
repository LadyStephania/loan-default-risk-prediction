// Browser version of src/features.py + XGBoost prediction.
// Keep this in sync with src/features.py. tests/parity_check.js verifies that it
// gives the same probabilities as the Python model.

const sum = (a) => a.reduce((s, x) => s + x, 0);

// customer = { limit, age, sex, education, marriage, pay[6], bill[6], paid[6] }
// pay[0] / bill[0] / paid[0] are the most recent month (PAY_1, BILL_AMT1, PAY_AMT1).
function engineer(c) {
  const f = { LIMIT_BAL: c.limit, AGE: c.age };
  c.pay.forEach((v, i) => (f["PAY_" + (i + 1)] = v));
  c.bill.forEach((v, i) => (f["BILL_AMT" + (i + 1)] = v));
  c.paid.forEach((v, i) => (f["PAY_AMT" + (i + 1)] = v));

  // Repayment behaviour
  f.months_late = c.pay.filter((p) => p > 0).length;
  f.max_delay = Math.max(...c.pay);
  f.avg_delay = sum(c.pay.map((p) => Math.max(p, 0))) / 6;

  // Credit utilisation = bill / limit
  const util = c.bill.map((b) => b / c.limit);
  f.avg_utilisation = sum(util) / 6;
  f.max_utilisation = Math.max(...util);

  // Repayment ratio (+1 avoids dividing by zero; capped at 5)
  const billed = sum(c.bill.map((b) => Math.max(b, 0)));
  f.repay_ratio = Math.min(sum(c.paid) / (billed + 1), 5);

  // Is the bill growing?
  f.bill_trend = (c.bill[0] - c.bill[5]) / c.limit;

  // One-hot categories (education 0/5/6 and marriage 0 are folded into "other")
  const edu = [0, 5, 6].includes(c.education) ? 4 : c.education;
  const mar = c.marriage === 0 ? 3 : c.marriage;
  f["SEX_" + c.sex] = 1;
  f["EDUCATION_" + edu] = 1;
  f["MARRIAGE_" + mar] = 1;
  return f;
}

// Walk one tree from the root to a leaf and return the leaf value.
function walk(tree, x) {
  let n = 0;
  while (tree.l[n] !== -1) {
    // Thresholds are 32-bit floats in XGBoost but arrive here as 64-bit
    // decimals; fround makes the comparison identical to XGBoost's.
    n = x[tree.f[n]] < Math.fround(tree.v[n]) ? tree.l[n] : tree.r[n];
  }
  return tree.v[n];
}

// Returns the probability of default (0..1).
function predict(model, customer) {
  const feats = engineer(customer);
  // Math.fround: XGBoost compares in 32-bit floats, so we do too.
  const x = model.features.map((name) => Math.fround(feats[name] ?? 0));
  let margin = model.baseMargin;
  for (const t of model.trees) margin += walk(t, x);
  return 1 / (1 + Math.exp(-margin));
}

if (typeof module !== "undefined") module.exports = { engineer, predict };
