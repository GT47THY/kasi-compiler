/* Renders the KASI Compiler poster to a 1920x1080 PNG download. */
function renderKasiPoster() {
  const W = 1920;
  const H = 1080;
  const M = 110;
  const CW = 375;
  const CH = 372;
  const GAP = 66;
  const CY = 368;

  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const x = canvas.getContext('2d');

  function rounded(x0, y0, w, h, r) {
    const p = new Path2D();
    p.moveTo(x0 + r, y0);
    p.lineTo(x0 + w - r, y0);
    p.quadraticCurveTo(x0 + w, y0, x0 + w, y0 + r);
    p.lineTo(x0 + w, y0 + h - r);
    p.quadraticCurveTo(x0 + w, y0 + h, x0 + w - r, y0 + h);
    p.lineTo(x0 + r, y0 + h);
    p.quadraticCurveTo(x0, y0 + h, x0, y0 + h - r);
    p.lineTo(x0, y0 + r);
    p.quadraticCurveTo(x0, y0, x0 + r, y0);
    p.closePath();
    return p;
  }

  function box(x0, y0, w, h, r, fill, stroke, strokeWidth) {
    const p = rounded(x0, y0, w, h, r);
    if (fill) {
      x.fillStyle = fill;
      x.fill(p);
    }
    if (stroke) {
      x.strokeStyle = stroke;
      x.lineWidth = strokeWidth || 2;
      x.stroke(p);
    }
  }

  function text(value, x0, y0, font, color, align) {
    x.font = font;
    x.fillStyle = color;
    x.textAlign = align || 'left';
    x.textBaseline = 'alphabetic';
    x.fillText(value, x0, y0);
  }

  function line(x0, y0, x1, y1, color, width) {
    x.strokeStyle = color;
    x.lineWidth = width || 2;
    x.beginPath();
    x.moveTo(x0, y0);
    x.lineTo(x1, y1);
    x.stroke();
  }

  function arrow(endOfCard, startOfNextCard) {
    const y0 = 546;
    const shaftStart = endOfCard + 5;
    const shaftEnd = startOfNextCard - 18;
    const tip = startOfNextCard - 5;
    const g = x.createLinearGradient(shaftStart, 0, tip, 0);
    g.addColorStop(0, 'rgba(117,226,255,.18)');
    g.addColorStop(1, 'rgba(156,236,255,.98)');
    x.fillStyle = g;
    x.fillRect(shaftStart, y0 - 2, shaftEnd - shaftStart, 4);
    x.fillStyle = '#9cecff';
    x.beginPath();
    x.moveTo(tip, y0);
    x.lineTo(shaftEnd, y0 - 11);
    x.lineTo(shaftEnd, y0 + 11);
    x.closePath();
    x.fill();
  }

  function cardAt(index, accent) {
    const x0 = M + index * (CW + GAP);
    const g = x.createLinearGradient(0, CY, 0, CY + CH);
    g.addColorStop(0, 'rgba(17,34,61,.97)');
    g.addColorStop(1, 'rgba(8,18,35,.97)');
    box(x0, CY, CW, CH, 26, g, 'rgba(140,200,255,.20)');

    const top = x.createLinearGradient(x0, CY, x0 + CW, CY);
    top.addColorStop(0, 'rgba(255,255,255,0)');
    top.addColorStop(0.5, accent);
    top.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = top;
    x.fillRect(x0, CY, CW, 4);

    return x0;
  }

  /* Background */
  let g = x.createLinearGradient(0, 0, W, H);
  g.addColorStop(0, '#050812');
  g.addColorStop(0.5, '#081225');
  g.addColorStop(1, '#050812');
  x.fillStyle = g;
  x.fillRect(0, 0, W, H);

  g = x.createRadialGradient(1500, 180, 20, 1500, 180, 620);
  g.addColorStop(0, 'rgba(92,74,255,.30)');
  g.addColorStop(1, 'rgba(92,74,255,0)');
  x.fillStyle = g;
  x.fillRect(0, 0, W, H);

  g = x.createRadialGradient(260, 900, 20, 260, 900, 620);
  g.addColorStop(0, 'rgba(0,214,255,.22)');
  g.addColorStop(1, 'rgba(0,214,255,0)');
  x.fillStyle = g;
  x.fillRect(0, 0, W, H);

  x.strokeStyle = 'rgba(120,190,255,.055)';
  x.lineWidth = 1;
  for (let i = 0; i <= W; i += 64) {
    x.beginPath(); x.moveTo(i, 0); x.lineTo(i, H); x.stroke();
  }
  for (let i = 0; i <= H; i += 64) {
    x.beginPath(); x.moveTo(0, i); x.lineTo(W, i); x.stroke();
  }

  x.strokeStyle = 'rgba(120,230,255,.13)';
  x.lineWidth = 2;
  x.beginPath(); x.arc(1680, -140, 500, 0, Math.PI * 2); x.stroke();
  x.beginPath(); x.arc(1680, -140, 650, 0, Math.PI * 2); x.stroke();

  /* Header */
  box(M, 86, 420, 46, 23, 'rgba(7,20,38,.82)', 'rgba(99,230,255,.35)');
  x.beginPath(); x.arc(M + 27, 109, 6, 0, Math.PI * 2);
  x.fillStyle = '#5df2d0'; x.fill();
  text('AHEAD-OF-TIME PYTHON COMPILER', M + 48, 117, '700 19px Segoe UI', '#79e6ff');

  g = x.createLinearGradient(M, 0, M + 900, 0);
  g.addColorStop(0, '#ffffff');
  g.addColorStop(0.5, '#84f0ff');
  g.addColorStop(1, '#a99bff');
  x.font = '800 104px Segoe UI, Arial';
  x.fillStyle = g;
  x.textAlign = 'left';
  x.textBaseline = 'alphabetic';
  x.fillText('KASI COMPILER', M, 232);

  text(
    'Python source  →  inferred types  →  C  →  native executable',
    M, 282, '400 30px Segoe UI', '#9ab4cc'
  );

  /* Cards */
  const c0 = cardAt(0, '#65e6ff');
  const c1 = cardAt(1, '#a99bff');
  const c2 = cardAt(2, '#ff9d6c');
  const c3 = cardAt(3, '#62f3c2');

  const stages = ['01 · SOURCE', '02 · INFER', '03 · EMIT', '04 · RUN'];
  const suffixes = ['.py', 'ast', '.c', 'exe'];
  const accents = ['#65e6ff', '#a99bff', '#ff9d6c', '#62f3c2'];
  [c0, c1, c2, c3].forEach((x0, i) => {
    text(stages[i], x0 + 28, 414, '800 18px Segoe UI', accents[i]);
    text(suffixes[i], x0 + CW - 28, 414, '700 17px Consolas', '#5e7792', 'right');
    line(x0 + 28, 430, x0 + CW - 28, 430, 'rgba(255,255,255,.06)', 1);
  });

  /* Card 1: source */
  text('for i in range(40000000):', c0 + 28, 488, '22px Consolas', '#cfe3f5');
  text('    total += i', c0 + 28, 524, '22px Consolas', '#cfe3f5');
  text('print(total)', c0 + 28, 560, '22px Consolas', '#7de6ff');
  text('# no annotations', c0 + 28, 596, '22px Consolas', '#5f7892');

  /* Card 2: inference lattice */
  function lattice(x0, y0, w, label) {
    box(x0, y0, w, 48, 12, 'rgba(54,43,112,.45)', 'rgba(169,155,255,.55)');
    text(label, x0 + w / 2, y0 + 31, '700 19px Consolas', '#dcd5ff', 'center');
  }
  lattice(c1 + 28, 480, 120, 'int');
  lattice(c1 + 180, 544, 160, 'int64_t');
  lattice(c1 + 28, 600, 120, 'range');
  line(c1 + 148, 504, c1 + 180, 568, 'rgba(169,155,255,.45)', 2);
  line(c1 + 148, 624, c1 + 180, 568, 'rgba(169,155,255,.45)', 2);

  /* Card 3: C */
  text('int64_t total = 0;', c2 + 28, 488, '22px Consolas', '#cfe3f5');
  text('for (int64_t i = 0;', c2 + 28, 524, '22px Consolas', '#cfe3f5');
  text('    i < 40000000; ++i)', c2 + 28, 560, '22px Consolas', '#cfe3f5');
  text('  total += i;', c2 + 28, 596, '22px Consolas', '#cfe3f5');

  /* Card 4: native binary */
  box(c3 + 80, 456, 215, 160, 26, 'rgba(10,29,32,.95)', 'rgba(98,243,194,.60)');
  for (let i = c3 + 82; i < c3 + 295; i += 16) {
    line(i, 458, i, 614, 'rgba(98,243,194,.10)', 1);
  }
  text('K', c3 + 187.5, 552, '900 86px Segoe UI', '#8affd7', 'center');
  text('STANDALONE BINARY', c3 + 187.5, 648, '700 19px Segoe UI', '#7fe9c6', 'center');

  /* Consistent titles and details */
  const titles = [
    'Normal Python',
    'Type lattice',
    'Native C',
    'Native executable'
  ];
  const details = [
    'No decorators. No rewrites. No annotations.',
    'int → int64_t · range → native loop',
    'Boxing removed; checks elided',
    'No CPython ABI. No Python runtime.'
  ];
  [c0, c1, c2, c3].forEach((x0, i) => {
    text(titles[i], x0 + 28, 676, '750 34px Segoe UI', '#f3fbff');
    text(details[i], x0 + 28, 708, '400 20px Segoe UI', '#8ea9c2');
  });

  /* Arrows between cards */
  arrow(c0 + CW, c1);
  arrow(c1 + CW, c2);
  arrow(c2 + CW, c3);

  /* Badges aligned across the full content width */
  const badges = [
    { v: '466×', l: 'MEASURED ON 40M LOOP', c: '#ffd08a', f: '850 46px Segoe UI' },
    { v: '100×', l: 'LARGE COMPUTE WORKLOADS', c: '#c2b4ff', f: '850 46px Segoe UI' },
    { v: 'MULTICORE', l: 'SAFE AUTOMATIC REDUCTIONS', c: '#7ef2ca', f: '800 38px Segoe UI' },
    { v: '0', l: 'ANNOTATIONS REQUIRED', c: '#ffffff', f: '850 46px Segoe UI' }
  ];
  const BW = 408;
  const BGAP = 22;
  badges.forEach((b, i) => {
    const x0 = M + i * (BW + BGAP);
    box(x0, 856, BW, 108, 20, 'rgba(9,21,40,.86)', 'rgba(255,255,255,.14)');
    text(b.v, x0 + 28, 920, b.f, b.c);
    text(b.l, x0 + 28, 948, '700 14px Segoe UI', '#7e9bb5');
  });

  /* Footer */
  text('KASI COMPILER · MIT LICENSE · v0.2.0+', M, 1036, '400 17px Segoe UI', '#4f6c87');
  text('parse → infer → emit C → compile native', W - M, 1036, '400 17px Segoe UI', '#4f6c87', 'right');

  return new Promise((resolve) => {
    canvas.toBlob((blob) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'kasi-compiler-1080p.png';
      document.body.appendChild(a);
      a.click();
      a.remove();
      resolve({ bytes: blob.size, width: W, height: H });
    }, 'image/png');
  });
}
