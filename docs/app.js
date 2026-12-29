// The same steps as src/features.py, for one home at a time.
const T = 1035, DAY0 = Date.UTC(2014, 0, 1), date = i => new Date(DAY0 + i * 864e5);
const MO = Array.from({length: T}, (_, i) => (date(i).getUTCFullYear() - 2014) * 12 + date(i).getUTCMonth()), DOW = Array.from({length: T}, (_, i) => date(i).getUTCDay());
const f32 = Math.fround, first = k => MO.indexOf(k), last = k => MO.lastIndexOf(k) + 1;
const nm = a => { let s = 0, c = 0; for (const v of a) if (!isNaN(v)) { s += v; c++; } return c ? s / c : NaN; };
function longest(b) { let m = 0, c = 0; for (const v of b) { c = v ? c + 1 : 0; if (c > m) m = c; } return m; }
function features(x, prof) {
  const has = x.map(v => v !== null && !isNaN(v)), Z = x.map((v, i) => has[i] ? f32(v) : 0), F = {}; let S = 0, cnt = 0, mx = 0;
  for (let i = 0; i < T; i++) if (has[i]) { S += Z[i]; cnt++; mx = Math.max(mx, Z[i]); }
  const c1 = Math.max(cnt, 1), mean = S / c1, eps = .01 + .02 * mean, C = [0], K = [0]; for (let i = 0; i < T; i++) { C.push(C[i] + Z[i]); K.push(K[i] + (has[i] ? 1 : 0)); }
  const avg = (a, b) => K[b] - K[a] >= 5 ? (C[b] - C[a]) / (K[b] - K[a]) : NaN, M = [], N = []; for (let k = 0; k < 34; k++) { M.push(avg(first(k), last(k))); N.push(M[k] / (mean + eps)); }
  let v2 = 0; for (let i = 0; i < T; i++) if (has[i]) v2 += (Z[i] - mean) ** 2;
  F.mean_use = Math.log1p(mean); F.variation = Math.sqrt(v2 / c1) / (mean + eps); F.max_ratio = Math.log1p(mx / (mean + eps)); N.forEach((v, k) => F["month_" + String(k).padStart(2, "0")] = v);
  const zero = Z.map((v, i) => has[i] && v === 0), low = Z.map((v, i) => has[i] && v < .1 * mean), n = b => b.filter(Boolean).length; F.zero_share = n(zero) / c1; F.zero_run = longest(zero);
  for (let q = 0; q < 12; q++) { const a = Math.floor(q * T / 12), b = Math.floor((q + 1) * T / 12), h = K[b] - K[a]; F["zero_q" + q] = h >= 5 ? n(zero.slice(a, b)) / h : NaN; F["gap_q" + q] = (b - a - h) / (b - a); }
  F.low_share = n(low) / c1; F.low_run = longest(low);
  for (const w of [30, 90, 180]) { let d = -9, r = -9, at = NaN, left = NaN, any = false; const need = Math.floor(w / 3);
    for (let t = w; t < T - w + 1; t += 5) { const cb = K[t] - K[t - w], ca = K[t + w] - K[t]; if (cb < need || ca < need) continue; any = true; const B = (C[t] - C[t - w]) / cb, A = (C[t + w] - C[t]) / ca, D = (B - A) / (mean + eps); if (D > d) { d = D; at = t; left = A / (B + eps); } r = Math.max(r, -D); }
    F["drop_" + w] = any ? d : NaN; F[`drop_${w}_when`] = at; F[`drop_${w}_left`] = left; F["rise_" + w] = any ? r : NaN; }
  for (const s of [3, 6, 12]) F["yoy_" + s] = Math.log((nm(M.slice(34 - s)) + eps) / (nm(M.slice(22 - s, 22)) + eps));
  F.yoy_prev = Math.log((nm(M.slice(12, 22)) + eps) / (nm(M.slice(0, 10)) + eps)); F.end_vs_all = nm(M.slice(31)) / (mean + eps);
  let d1 = 0, dc = 0, same = 0, gaps = 0; for (let i = 1; i < T; i++) { if (has[i] && has[i - 1]) { dc++; d1 += Math.abs(Z[i] - Z[i - 1]); if (Z[i] === Z[i - 1] && Z[i] > 0) same++; } if (!has[i] && has[i - 1]) gaps++; }
  F.day_change = d1 / Math.max(dc, 1) / (mean + eps); F.repeat_share = same / c1; const we = [0, 0, 0, 0]; for (let i = 0; i < T; i++) if (has[i]) { const k = DOW[i] === 0 || DOW[i] === 6 ? 0 : 2; we[k] += Z[i]; we[k + 1]++; }
  F.weekend = we[0] / Math.max(we[1], 1) / (we[2] / Math.max(we[3], 1) + eps); const R = Z.map((v, i) => has[i] ? v - mean : 0); let v = 1e-9; for (const r of R) v += r * r;
  for (const l of [1, 7, 30]) { let s = 0; for (let i = l; i < T; i++) s += R[i] * R[i - l]; F["rhythm_" + l] = s / v; }
  F.summer = nm([6, 7, 18, 19, 30, 31].map(k => M[k])) / (mean + eps); F.winter = nm([0, 1, 12, 13, 24, 25].map(k => M[k])) / (mean + eps);
  const pm = prof.reduce((a, b) => a + b) / 34; let pq = 0, pp = 0, qq = 0; for (let k = 0; k < 34; k++) if (!isNaN(N[k])) { const a = N[k] - 1, b = prof[k] - pm; pq += a * b; pp += a * a; qq += b * b; } F.like_others = pq / (Math.sqrt(pp * qq) + 1e-9);
  F.gap_share = (T - cnt) / T; F.gap_run = longest(has.map(h => !h)); F.first_day = cnt ? has.indexOf(true) : T; F.gap_count = gaps; return F;
}
function score(f, trees) {                                  // returns the score and how much each feature moved it
  let s = 0; const c = new Float64Array(f.length); for (const [ft, th, nl, l, r, val] of trees) { let i = 0; while (ft[i] >= 0) { const v = f[ft[i]], left = isNaN(v) ? (nl[i] === 2 ? 0 <= th[i] : nl[i] === 1) : v <= th[i], j = left ? l[i] : r[i]; c[ft[i]] += val[j] - val[i]; i = j; } s += val[i]; } return {s, c}; }
const pval = (h, s) => { let a = 0, b = h.length; while (a < b) { const m = (a + b) >> 1; if (h[m] < s) a = m + 1; else b = m; } return (1 + h.length - a) / (h.length + 1); };
if (typeof module !== "undefined") module.exports = {features, score, pval};
