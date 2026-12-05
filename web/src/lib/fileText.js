// Extract plain text from .txt, .docx and .pdf files in the browser.
// JSZip and pdf.js are bundled as lazy chunks, loaded only when a file of that type arrives.

async function docxText(buf) {
  const { default: JSZip } = await import('jszip');
  const zip = await JSZip.loadAsync(buf);
  const xml = await zip.file('word/document.xml').async('string');
  const doc = new DOMParser().parseFromString(xml, 'application/xml');
  const W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main';
  const paras = doc.getElementsByTagNameNS(W, 'p');
  const counters = {};
  const lines = [];
  for (const p of paras) {
    let text = '';
    const walk = (n) => {
      for (const c of n.childNodes) {
        if (c.namespaceURI === W && c.localName === 't') text += c.textContent;
        else if (c.namespaceURI === W && c.localName === 'tab') text += '\t';
        else if (c.namespaceURI === W && (c.localName === 'br' || c.localName === 'cr')) text += '\n';
        else if (c.childNodes && c.childNodes.length) walk(c);
      }
    };
    walk(p);
    // Word's automatic list numbering is not in the text; rebuild "1." / "(a)" prefixes.
    const numPr = p.getElementsByTagNameNS(W, 'numPr')[0];
    if (numPr && text.trim()) {
      const ilvlEl = numPr.getElementsByTagNameNS(W, 'ilvl')[0];
      const numIdEl = numPr.getElementsByTagNameNS(W, 'numId')[0];
      const ilvl = ilvlEl ? Number(ilvlEl.getAttributeNS(W, 'val') || ilvlEl.getAttribute('w:val') || 0) : 0;
      const numId = numIdEl ? numIdEl.getAttributeNS(W, 'val') || numIdEl.getAttribute('w:val') : '0';
      const key = `${numId}`;
      counters[key] = counters[key] || [];
      counters[key][ilvl] = (counters[key][ilvl] || 0) + 1;
      counters[key].length = ilvl + 1;
      const n = counters[key][ilvl];
      const prefix = ilvl === 0 ? `${n}. ` : ilvl === 1 ? `(${String.fromCharCode(96 + n)}) ` : `(${['i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x'][n - 1] || n}) `;
      text = prefix + text;
    }
    lines.push(text);
  }
  return lines.join('\n');
}

async function pdfText(buf) {
  const pdfjs = await import('pdfjs-dist');
  const workerUrl = (await import('pdfjs-dist/build/pdf.worker.min.mjs?url')).default;
  pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
  const doc = await pdfjs.getDocument({ data: new Uint8Array(buf), isEvalSupported: false }).promise;
  const out = [];
  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const content = await page.getTextContent();
    let line = '';
    let lastY = null;
    for (const it of content.items) {
      const y = it.transform ? Math.round(it.transform[5]) : null;
      if (lastY !== null && y !== null && Math.abs(y - lastY) > 2 && line) {
        out.push(line);
        line = '';
      }
      line += it.str;
      if (it.hasEOL) {
        out.push(line);
        line = '';
      }
      lastY = y;
    }
    if (line) out.push(line);
  }
  return out.join('\n');
}

export async function fileToText(file) {
  const name = (file.name || '').toLowerCase();
  if (name.endsWith('.docx')) return docxText(await file.arrayBuffer());
  if (name.endsWith('.pdf') || file.type === 'application/pdf') return pdfText(await file.arrayBuffer());
  return file.text();
}
