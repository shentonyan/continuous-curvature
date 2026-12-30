// Run with node --test tests/exports.test.mjs. No browser or packages needed.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const section = (from, to) => html.slice(html.indexOf(from), html.indexOf(to, html.indexOf(from)));
const { codeFor, svgPath, drawTile } = runInNewContext(
  section('var D = Math.PI', 'function bez(') +
  section('function drawTile(', '/* ---------------- Wiring') +
  '({codeFor,svgPath,drawTile})',
  { el: (_, attrs) => ({ ...attrs, style: {} }), document: {
    getElementById: () => ({ appendChild: path => { preview = path.d; } })
  }}
);
let preview;

// Read back the Swift drawing calls as absolute points on the reference square.
function swiftPoints(code) {
  const out = [];
  for (const line of code.split('\n').map(s => s.trim()).filter(s => s.startsWith('path.'))) {
    const n = (line.match(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi) || []).map(Number);
    if (line.startsWith('path.addCurve')) {
      const [x, y, , a, b, , c, d] = n; // Skip the digits in control1 and control2.
      out.push([a, b], [c, d], [x, y]);
    } else if (line.startsWith('path.addArc')) {
      assert.match(line, /clockwise: false/);
      const [x, y, r, start, end] = n;
      const at = deg => [x + r * Math.cos(deg * Math.PI / 180), y + r * Math.sin(deg * Math.PI / 180)];
      close(out.at(-1), at(start), 1e-7);
      assert.ok(end > start && end - start <= 90);
      out.push(at(end));
    } else if (!line.endsWith('closeSubpath()')) {
      assert.match(line, /^path\.(move|addLine)/);
      out.push(n);
    }
  }
  return out;
}
function close(a, b, epsilon = 0.001) {
  assert.equal(a.length, b.length);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < epsilon, JSON.stringify([a, b])));
}

// SVG relative cubics and arcs use four-decimal coordinates. Ignore zero-length
// segments at the pure-circle, pure-cubic and no-straight-edge limits.
function svgPoints(path) {
  const out = [];
  let x = 0, y = 0;
  for (const token of path.match(/[MLca][^MLcaZ]+/g)) {
    const n = token.slice(1).trim().split(/\s+/).map(Number);
    if (token[0] === 'c' || token[0] === 'a') {
      const [dx, dy] = n.slice(-2);
      if (!dx && !dy) continue;
      if (token[0] === 'c') out.push([x + n[0], y + n[1]], [x + n[2], y + n[3]]);
      x += dx; y += dy;
    } else {
      if (token[0] === 'L' && Math.hypot(x - n[0], y - n[1]) < .001) continue;
      [x, y] = n;
    }
    out.push([x, y]);
  }
  return out;
}
for (const r of [4, 48, 50, 72, 90]) {
  for (const s of [0, 0.2, 0.528665, 0.6, 1]) {
    test('Preview, SVG and SwiftUI geometry agree at r=' + r + ' s=' + s, () => {
      const svg = svgPath(200, 200, r, s);
      drawTile('t1', 't1c', s, r);
      assert.equal(preview, svg);
      assert.ok(codeFor('svg', r, s).includes('d="' + svg + '"'));
      const code = codeFor('swift', r, s);
      assert.match(code, /path\.closeSubpath\(\)/);
      assert.doesNotMatch(code, /\.\.\.|NaN|Infinity/);
      const actual = swiftPoints(code), expected = svgPoints(svg);
      assert.equal(actual.length, expected.length);
      actual.forEach((p, i) => close(p, expected[i]));
    });
  }
}
