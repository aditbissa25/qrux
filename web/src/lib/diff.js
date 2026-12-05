// Word-level diff (LCS) between two sentences, for the Shift view.
export function words(s) {
  return String(s).match(/[A-Za-z0-9'’-]+|[^\sA-Za-z0-9]/g) || [];
}

export function diffWords(a, b) {
  const A = words(a);
  const B = words(b);
  const n = A.length;
  const m = B.length;
  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--) dp[i][j] = A[i].toLowerCase() === B[j].toLowerCase() ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const ops = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (A[i].toLowerCase() === B[j].toLowerCase()) {
      ops.push({ t: 'same', w: B[j] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) ops.push({ t: 'del', w: A[i++] });
    else ops.push({ t: 'add', w: B[j++] });
  }
  while (i < n) ops.push({ t: 'del', w: A[i++] });
  while (j < m) ops.push({ t: 'add', w: B[j++] });
  // merge runs
  const out = [];
  for (const o of ops) {
    const last = out[out.length - 1];
    if (last && last.t === o.t) last.w.push(o.w);
    else out.push({ t: o.t, w: [o.w] });
  }
  const kept = ops.filter((o) => o.t === 'same').length;
  return { runs: out, kept, changed: ops.length - kept };
}

export function joinWords(ws) {
  let s = '';
  for (const w of ws) {
    if (!s) s = w;
    else if (/^[.,;:?!)\]]$/.test(w) || /[([]$/.test(s)) s += w;
    else s += ' ' + w;
  }
  return s;
}
