// Draws Figure 1 as SVG: node figure1.js OUT.svg  (build_figures.py checks its numbers and makes the PDF)
// Canvas 1300 x 740 units = 6.5 x 3.7 in, so 20 units = 7.2 pt.
const W = 1300, H = 740, INK = '#1F2430', SOFT = '#5C616B';
const C = {ref: '#2B3550', teach: '#69748C', quant: '#0B62A8', prune: '#C8500A', clin: '#7B2D8B', native: '#00806A'};
const T = {ref: '#EDF0F5', quant: '#E1EDF8', prune: '#FCEADD', clin: '#F1E5F5', native: '#DDF1EC', test: '#FCECE8'};
const texts = [], out = [];
const mix = (a, b, k) => '#' + [1, 3, 5].map(i => Math.round(parseInt(a.slice(i, i + 2), 16) * (1 - k) + parseInt(b.slice(i, i + 2), 16) * k).toString(16).padStart(2, '0')).join('');
const f = v => +v.toFixed(1);
const put = s => out.push(s);
const text = (x, y, s, size = 20, weight = 'Regular', color = INK, anchor = 'middle') => texts.push({x, y, s, size, weight, color, anchor});
const poly = (p, fill, extra = '') => put(`<path d="M${p.map(q => f(q[0]) + ' ' + f(q[1])).join('L')}Z" fill="${fill}" ${extra}/>`);
const rect = (x, y, w, h, r, fill, extra = '') => put(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" ${extra}/>`);
const circ = (x, y, r, fill, extra = '') => put(`<circle cx="${f(x)}" cy="${f(y)}" r="${f(r)}" fill="${fill}" ${extra}/>`);
const group = (name, fn) => { put(`<g id="${name}">`); fn(); put('</g>'); };

// one layer of a model: a flat plate seen from above, with its weights as cells
function plate(cx, cy, w, t, col, o = {}) {
  const h = w * 0.5, n = o.n || 4;
  if (o.ghost) return poly([[cx, cy - h], [cx + w, cy], [cx, cy + h], [cx - w, cy]], 'white', `fill-opacity="0.65" stroke="${col}" stroke-width="2" stroke-dasharray="6 5"`);
  poly([[cx - w, cy], [cx, cy + h], [cx, cy + h + t], [cx - w, cy + t]], mix(col, '#000000', 0.12));
  poly([[cx + w, cy], [cx, cy + h], [cx, cy + h + t], [cx + w, cy + t]], mix(col, '#000000', 0.38));
  poly([[cx, cy - h], [cx + w, cy], [cx, cy + h], [cx - w, cy]], mix(col, '#FFFFFF', 0.16));
  if (!o.cells) return;
  const P = (u, v) => [cx + (u - v) * w, cy - h + (u + v) * h];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const g = 0.12 / n, a = i / n + g, b = (i + 1) / n - g, c = j / n + g, d = (j + 1) / n - g;
    const gone = (o.gone || []).includes(i * n + j);
    poly([P(a, c), P(b, c), P(b, d), P(a, d)], gone ? '#FFFFFF' : mix(col, '#FFFFFF', 0.42));
  }
}
function model(cx, base, n, w, t, gap, col, o = {}) { // drawn from the bottom layer up
  for (let k = 0; k < n; k++) plate(cx, base - k * gap, w, t, col, {cells: true, n: o.n, gone: o.gone && (o.gone[k] || o.gone.all), ghost: (o.ghost || []).includes(k)});
}
// a drawn endoscopy view: folds of the bowel wall, one small polyp, light from the scope
function scope(x, y, r, a = 2.4, hue = '#EFA79B', k0 = 0) {
  circ(x, y, r, '#1B1F2A'); circ(x, y, r * 0.93, mix('#EFA79B', hue, k0));
  [[0.74, '#E58F84'], [0.54, '#D5756C'], [0.35, '#B4544F'], [0.17, '#6E2B2E']].forEach(([k, c], i) => put(`<ellipse cx="${f(x + r * 0.05 * i)}" cy="${f(y - r * 0.045 * i)}" rx="${f(r * k)}" ry="${f(r * k * 0.92)}" fill="${mix(c, hue, k0)}"/>`));
  const px = x + Math.cos(a) * r * 0.58, py = y + Math.sin(a) * r * 0.58;
  circ(px + r * 0.02, py + r * 0.035, r * 0.17, '#A8433F'); circ(px, py, r * 0.16, '#FFD3C4'); circ(px - r * 0.045, py - r * 0.05, r * 0.05, '#FFFFFF');
  circ(px, py, r * 0.27, 'none', `stroke="#FFFFFF" stroke-width="${f(Math.max(1.6, r * 0.045))}" stroke-dasharray="${f(r * 0.16)} ${f(r * 0.1)}"`);
}
function arrow(x0, x1, y, col = INK) {
  put(`<path d="M${x0} ${y}H${x1 - 9}" stroke="${col}" stroke-width="3" stroke-linecap="round" fill="none"/>`);
  poly([[x1, y], [x1 - 13, y - 7.5], [x1 - 13, y + 7.5]], col);
}

// ---------- a ----------
text(0, 24, 'a', 28, 'Bold', INK, 'start'); text(30, 24, 'What we did', 23, 'Semi Bold', INK, 'start');
group('Teach', () => {
  rect(0, 44, 228, 262, 14, T.ref); text(114, 74, 'Teach', 21, 'Semi Bold');
  model(58, 212, 6, 46, 9, 18, C.teach); model(182, 212, 4, 36, 8, 16, C.ref);
  arrow(112, 140, 190);
  text(58, 264, 'teacher'); text(58, 289, '7B', 20, 'Regular', SOFT); text(182, 264, 'student'); text(182, 289, '3B', 20, 'Regular', SOFT);
});
arrow(233, 261, 175);
const tile = (name, x, w, key, l1, l2, draw) => group(name, () => { rect(x, 86, w, 208, 10, T[key]); draw(x + w / 2); text(x + w / 2, 257, l1); text(x + w / 2, 281, l2); });
group('Compress', () => {
  rect(266, 44, 456, 262, 14, 'white', 'stroke="#C9CED8" stroke-width="2"');
  text(494, 74, 'Compress the student', 21, 'Semi Bold');
  tile('Fewer bits', 276, 140, 'quant', 'fewer bits', 'per number', x => model(x, 200, 4, 40, 2.5, 20, C.quant, {n: 4}));
  tile('Parts removed', 424, 140, 'prune', 'parts or layers', 'removed', x => model(x, 200, 4, 40, 8, 20, C.prune, {gone: {0: [15, 11], 1: [15], 3: [1, 6, 8, 11, 13]}, ghost: [2]}));
  tile('Clinical score', 572, 140, 'clin', 'removed by', 'clinical score', x => { model(x, 200, 4, 40, 8, 20, C.clin, {gone: {0: [14], 1: [15, 7], 2: [13, 15], 3: [2, 4, 7, 12, 9]}}); scope(x + 40, 116, 22, 2.4); });
});
text(741, 182, 'or', 20, 'Regular', SOFT);
group('Start small', () => {
  rect(760, 44, 140, 262, 14, T.native); text(830, 74, 'Start small', 21, 'Semi Bold');
  model(830, 200, 2, 32, 8, 18, C.native, {n: 3}); text(830, 257, 'a native'); text(830, 281, '2B model');
});
arrow(905, 935, 175);
group('Test', () => {
  rect(940, 44, 360, 262, 14, T.test); text(1120, 74, 'Test', 21, 'Semi Bold');
  scope(1026, 164, 60);
  [[0, 0, 2.2, '#F2B36B'], [1, 0, 0.6, '#D9788F'], [2, 0, 3.6, '#F3C9A8'], [0, 1, 5.4, '#C96A5B'], [1, 1, 2.6, '#E8B7C4'], [2, 1, 1.2, '#D98B4F']].forEach(([i, j, a, hue]) => scope(1143 + 57 * i, 135 + 59 * j, 25.5, a, hue, 0.38));
  text(1026, 257, 'our source'); text(1026, 281, '19 small polyps', 20, 'Regular', SOFT);
  text(1200, 257, '6 other centres'); text(1200, 281, '1,424 small polyps', 20, 'Regular', SOFT);
});

// ---------- b ----------
text(0, 352, 'b', 28, 'Bold', INK, 'start');
text(30, 352, 'What we found: per 100 small polyps from the other centres', 23, 'Semi Bold', INK, 'start');
const pts = []; // 100 evenly spread places inside a round view
for (let k = 0; k < 100; k++) { const r = 92 * Math.sqrt((k + 0.5) / 100), a = k * Math.PI * (3 - Math.sqrt(5)); pts.push([r * Math.cos(a), r * Math.sin(a)]); }
pts.sort((p, q) => q[1] - p[1]); // filled from the bottom, like a gauge
const found = [66, 55, 65, 59], xs = [128, 476, 824, 1172], y0 = 535;
const heads = [['Unpruned', ''], ['30 % pruned', 'threshold as shipped'], ['30 % pruned', 'threshold set again'], ['Whole layers removed', 'threshold set again']];
const notes = [['balanced accuracy 0.75', ''], ['balanced accuracy 0.75', ''], ['same false-alarm rate', ''], ['same false-alarm rate', '']];
const say = [['our reference', C.ref], ['looks as good, misses more', C.prune], ['most of the loss was caution', C.prune], ['a real loss remains', C.prune]];
const cross = (x, y, q = 4.6) => put(`<path d="M${f(x - q)} ${f(y - q)}L${f(x + q)} ${f(y + q)}M${f(x + q)} ${f(y - q)}L${f(x - q)} ${f(y + q)}" stroke="#FF5A6E" stroke-width="3.4" stroke-linecap="round" fill="none"/>`);
group('Key', () => {
  rect(918, 330, 382, 30, 15, '#222A3E');
  circ(942, 345, 6.6, '#F4F6FA'); circ(960, 345, 6.6, '#FF9B57'); text(974, 352, 'found', 20, 'Regular', '#FFFFFF', 'start');
  circ(1052, 345, 5.6, 'none', 'stroke="#8791A8" stroke-width="1.7"'); text(1066, 352, 'missed', 20, 'Regular', '#FFFFFF', 'start');
  cross(1156, 345); text(1170, 352, 'extra missed', 20, 'Regular', '#FFFFFF', 'start');
});
put('<path d="M998 384V734" stroke="#C9CED8" stroke-width="2" fill="none"/>');
found.forEach((n, i) => group(heads[i][0] + ', ' + n + ' found', () => {
  const x = xs[i], hot = i ? '#FF9B57' : '#F4F6FA';
  text(x, i ? 389 : 401, heads[i][0], 21, 'Semi Bold'); if (heads[i][1]) text(x, 414, heads[i][1], 20, 'Regular', SOFT);
  circ(x, y0, 108, '#10141F'); circ(x, y0, 103, '#222A3E');
  pts.forEach(([a, b], k) => k < n ? circ(x + a, y0 + b, 6.6, hot) : k < 66 ? cross(x + a, y0 + b) : circ(x + a, y0 + b, 5.6, 'none', 'stroke="#8791A8" stroke-width="1.7"'));
  text(x, 681, n + ' found', 32, 'Bold', say[i][1]);
  text(x, 709, notes[i][0], 20, 'Regular', SOFT); text(x, 734, say[i][0], 20, 'Semi Bold', say[i][1]);
}));
arrow(262, 342, y0 + 20); text(302, y0 + 2, 'prune'); arrow(610, 690, y0 + 20); text(650, y0 - 22, 'set the'); text(650, y0 + 2, 'threshold');

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="${W}" height="${H}" fill="white"/>${out.join('')}</svg>`;
const weight = {Regular: 400, 'Semi Bold': 600, Bold: 700};
const words = texts.map(t => `<text x="${t.x}" y="${t.y}" font-family="Inter" font-size="${t.size}" font-weight="${weight[t.weight]}" fill="${t.color}" text-anchor="${t.anchor}">${t.s}</text>`).join('');
require('fs').writeFileSync(process.argv[2], svg.replace('</svg>', words + '</svg>'));
