// Helpers that read the exported reports without assuming more structure than they have.
export function dig(obj, ...paths) {
  for (const p of paths) {
    let cur = obj;
    for (const k of p.split('.')) {
      if (cur == null) break;
      cur = cur[k];
    }
    if (cur != null) return cur;
  }
  return undefined;
}

export function headlineMetrics(evalReport, info) {
  const cls = info && info.models && info.models.classifier;
  const accuracy = dig(evalReport || {}, 'test.accuracy', 'accuracy', 'classifier.accuracy', 'full.accuracy', 'model.accuracy') ?? (cls ? cls.accuracy : undefined);
  const macro_f1 = dig(evalReport || {}, 'test.macro_f1', 'macro_f1', 'classifier.macro_f1', 'full.macro_f1', 'model.macro_f1') ?? (cls ? cls.macro_f1 : undefined);
  return { accuracy: typeof accuracy === 'number' ? accuracy : null, macro_f1: typeof macro_f1 === 'number' ? macro_f1 : null };
}
