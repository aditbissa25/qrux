import { useMemo, useState } from 'react';
import { textWidth, FONTS, useFontsReady } from '../lib/measure.js';

const LEVEL = 54;
const LEAF_GAP = 18;

function parseRule(rule) {
  if (!rule || typeof rule !== 'string') return null;
  const m = rule.split(/->|→/);
  if (m.length < 2) return null;
  const lhs = m[0].trim();
  const rhs = m.slice(1).join('->').trim().split(/\s+/).filter(Boolean).map((s) => s.replace(/^['"]|['"]$/g, ''));
  return { lhs, rhs };
}

function yieldOf(node, tokens) {
  if (node.token != null) return [tokens[node.token] ? tokens[node.token].text : ''];
  return (node.children || []).flatMap((c) => yieldOf(c, tokens));
}

// Find the node the fired rule expanded: label == LHS and children match the RHS if possible.
function findRuleNode(root, rule) {
  if (!rule) return null;
  let first = null;
  const walk = (n, path) => {
    if (n.label === rule.lhs) {
      if (!first) first = path;
      const kids = (n.children || []).map((c) => c.label);
      if (kids.length === rule.rhs.length && kids.every((k, i) => k === rule.rhs[i] || (rule.rhs[i] || '').toLowerCase() === String(k).toLowerCase())) return path;
    }
    for (let i = 0; i < (n.children || []).length; i++) {
      const r = walk(n.children[i], `${path}.${i}`);
      if (r) return r;
    }
    return null;
  };
  return walk(root, '0') || first;
}

function layout(tree, tokens, collapsed) {
  const nodes = [];
  const edges = [];
  let cursor = 14;
  let maxDepth = 0;
  const words = [];
  const build = (n, depth, path) => {
    maxDepth = Math.max(maxDepth, depth);
    const isLeaf = n.token != null;
    const isCollapsed = !isLeaf && collapsed.has(path);
    const labelW = textWidth(String(n.label), FONTS.node) + 16;
    const node = { path, label: String(n.label), depth, isLeaf, isCollapsed, labelW, children: [] };
    nodes.push(node);
    if (isLeaf || isCollapsed || !(n.children && n.children.length)) {
      const text = isLeaf ? (tokens[n.token] ? tokens[n.token].text : '?') : yieldOf(n, tokens).join(' ');
      const tw = textWidth(text, isCollapsed ? FONTS.wordSm : FONTS.word);
      const w = Math.max(tw, labelW) + LEAF_GAP;
      node.x = cursor + w / 2;
      node.text = text;
      node.textW = tw;
      node.token = n.token;
      cursor += w;
      words.push(node);
    } else {
      const kids = n.children.map((c, i) => build(c, depth + 1, `${path}.${i}`));
      node.children = kids;
      node.x = (kids[0].x + kids[kids.length - 1].x) / 2;
      for (const k of kids) edges.push({ from: node, to: k });
    }
    return node;
  };
  build(tree, 0, '0');
  return { nodes, edges, words, width: cursor + 14, maxDepth };
}

export default function CfgTree({ cfg, tokens, category, hover, setHover, compact = false }) {
  const fontsReady = useFontsReady();
  const [collapsed, setCollapsed] = useState(() => new Set());
  const tree = cfg && cfg.tree;
  const rule = useMemo(() => parseRule(cfg && cfg.rule), [cfg]);
  const rulePath = useMemo(() => (tree ? findRuleNode(tree, rule) : null), [tree, rule]);
  const L = useMemo(() => (tree ? layout(tree, tokens, collapsed) : null), [tree, tokens, collapsed, fontsReady]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!tree || !L) return null;

  const level = compact ? 44 : LEVEL;
  const wordsY = (L.maxDepth + 1) * level + 18;
  const height = wordsY + 30;
  const yOf = (n) => 22 + n.depth * level;
  const toggle = (path) =>
    setCollapsed((s) => {
      const n = new Set(s);
      if (n.has(path)) n.delete(path);
      else n.add(path);
      return n;
    });
  const ruleKids = new Set();
  if (rulePath) {
    const rn = L.nodes.find((n) => n.path === rulePath);
    if (rn) rn.children.forEach((c) => ruleKids.add(c.path));
  }

  return (
    <div className="hscroll" tabIndex={0} aria-label="Grammar parse tree, scrollable">
      <svg width={L.width} height={height} viewBox={`0 0 ${L.width} ${height}`} className={`cfg-tree cat-${category || 'none'}`} role="img" aria-label="Context-free grammar parse tree">
        {L.edges.map((e) => {
          const onRule = e.from.path === rulePath;
          const y1 = yOf(e.from) + 10;
          const y2 = yOf(e.to) - 10;
          const midY = (y1 + y2) / 2;
          return (
            <path
              key={`${e.from.path}-${e.to.path}`}
              d={`M ${e.from.x} ${y1} C ${e.from.x} ${midY}, ${e.to.x} ${midY}, ${e.to.x} ${y2}`}
              className={`tree-edge ${onRule ? 'rule' : ''}`}
              style={{ '--d': `${e.to.depth * 55}ms` }}
              pathLength="1"
            />
          );
        })}
        {L.words.map((n) => {
          const y = yOf(n);
          const hot = n.token != null && hover === n.token;
          return (
            <g key={`w-${n.path}`} className={`tree-word ${hot ? 'hot' : ''}`} style={{ '--d': `${n.depth * 55 + 80}ms` }}>
              {n.isCollapsed ? (
                <path d={`M ${n.x} ${y + 10} L ${n.x - n.textW / 2 - 4} ${wordsY - 14} L ${n.x + n.textW / 2 + 4} ${wordsY - 14} Z`} className="tree-tri" />
              ) : (
                <path d={`M ${n.x} ${y + 10} L ${n.x} ${wordsY - 14}`} className="tree-drop" />
              )}
              <text
                x={n.x}
                y={wordsY + 2}
                textAnchor="middle"
                className={n.isCollapsed ? 'tree-yield' : 'tree-leaf'}
                onMouseEnter={() => n.token != null && setHover && setHover(n.token)}
                onMouseLeave={() => setHover && setHover(null)}
              >
                {n.text}
              </text>
            </g>
          );
        })}
        {L.nodes.map((n) => {
          const y = yOf(n);
          const onRule = n.path === rulePath;
          const kidOfRule = ruleKids.has(n.path);
          const interactive = !n.isLeaf && (n.children.length > 0 || n.isCollapsed);
          return (
            <g
              key={n.path}
              className={`tree-node ${n.isLeaf ? 'leaf' : ''} ${onRule ? 'rule' : ''} ${kidOfRule ? 'rule-kid' : ''} ${n.isCollapsed ? 'collapsed' : ''} ${interactive ? 'clickable' : ''}`}
              style={{ '--d': `${n.depth * 55}ms` }}
              transform={`translate(${n.x} ${y})`}
              onClick={interactive ? () => toggle(n.path) : undefined}
              onKeyDown={interactive ? (e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), toggle(n.path)) : undefined}
              tabIndex={interactive ? 0 : undefined}
              role={interactive ? 'button' : undefined}
              aria-expanded={interactive ? !n.isCollapsed : undefined}
              aria-label={interactive ? `${n.label} constituent, ${n.isCollapsed ? 'collapsed' : 'expanded'}` : undefined}
            >
              <rect x={-n.labelW / 2} y={-10} width={n.labelW} height={20} rx={6} className="tree-pill" />
              <text y={4} textAnchor="middle" className="tree-label">
                {n.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export { parseRule };
