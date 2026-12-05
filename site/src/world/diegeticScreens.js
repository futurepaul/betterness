import { mulberry32 } from './materialsAndTextures.js';
import {
  drawRgb32ToCanvas,
  drawSpikyBirdToCanvas,
  renderCompressedLicensePlate,
  CSI_CONTRADICTORY_PLATES,
} from '../beats/neuralLab.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function roundRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function drawBirdAvatar(ctx, cx, cy, r, bgHex, birdHex = '#1d8cf8', crownHex = '#0f52ba', glasses = false) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = bgHex;
  ctx.fill();
  ctx.clip();

  ctx.fillStyle = birdHex;
  ctx.beginPath();
  ctx.ellipse(cx - r * 0.06, cy + r * 0.28, r * 0.58, r * 0.52, -0.15, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#ffe4b8';
  ctx.beginPath();
  ctx.ellipse(cx + r * 0.08, cy + r * 0.42, r * 0.42, r * 0.36, -0.1, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = crownHex;
  ctx.beginPath();
  ctx.arc(cx + r * 0.04, cy - r * 0.14, r * 0.42, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#fb923c';
  ctx.beginPath();
  ctx.moveTo(cx + r * 0.38, cy - r * 0.22);
  ctx.lineTo(cx + r * 0.76, cy - r * 0.10);
  ctx.lineTo(cx + r * 0.38, cy - r * 0.01);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(cx + r * 0.16, cy - r * 0.18, r * 0.13, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#090d16';
  ctx.beginPath();
  ctx.arc(cx + r * 0.18, cy - r * 0.18, r * 0.085, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(cx + r * 0.205, cy - r * 0.21, r * 0.032, 0, Math.PI * 2);
  ctx.fill();

  if (glasses) {
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = Math.max(2, r * 0.07);
    ctx.beginPath();
    ctx.arc(cx + r * 0.17, cy - r * 0.18, r * 0.18, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.restore();
  ctx.strokeStyle = 'rgba(255,255,255,0.18)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();
}

export function formatDominoHeight(step) {
  if (step >= 58) return '384,400 km (Moon)';
  const meters = 0.01 * Math.pow(1.5, step - 1);
  if (meters < 1) return `${(meters * 100).toFixed(1)} cm`;
  if (meters < 1000) return `${meters.toFixed(1)} m`;
  if (meters < 1e6) return `${(meters / 1000).toFixed(2)} km`;
  return `${(meters / 1000).toLocaleString('en-US', { maximumFractionDigits: 0 })} km`;
}

// ============================================================================
// 1. SMARTPHONE "CHIRP" FEED + INLINE MOON-DOMINO VIDEO PLAYER (720 x 1480)
// ============================================================================
export function drawPhoneChirpCanvas(ctx, w = 720, h = 1480, state = {}, t = 0) {
  const scrollY = clamp(Number(state.scrollY) || 0, 0, 320);
  const dominoStep = clamp(Math.round(state.dominoStep ?? 30), 1, 58);
  const videoPlaying = state.videoPlaying !== false;

  ctx.save();
  ctx.clearRect(0, 0, w, h);

  // Rounded OLED screen clip
  roundRectPath(ctx, 4, 4, w - 8, h - 8, 72);
  ctx.fillStyle = '#090f1a';
  ctx.fill();
  ctx.clip();

  // Top midnight glow
  const topGrad = ctx.createLinearGradient(0, 0, 0, 240);
  topGrad.addColorStop(0, '#13233d');
  topGrad.addColorStop(1, '#090f1a');
  ctx.fillStyle = topGrad;
  ctx.fillRect(0, 0, w, 240);

  // ---- SCROLLABLE FEED BODY ----
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 156, w, h - 196);
  ctx.clip();
  ctx.translate(0, -scrollY);

  // POST 1: Levent Alpöge (@alpo_ge) — 17M lines of Lean 4 Riemann Hypothesis with Claude -> QED
  let y = 172;
  drawBirdAvatar(ctx, 64, y + 36, 33, '#102846', '#2563eb', '#1d4ed8');
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 25px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Levent Alpöge', 114, y + 27);
  ctx.fillStyle = '#38bdf8';
  ctx.fillText('✓', 298, y + 27);
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.font = '500 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('@alpo_ge · 4m', 328, y + 27);

  ctx.fillStyle = '#f1f5f9';
  ctx.font = '500 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Formalized the Riemann Hypothesis in Lean 4', 114, y + 66);
  ctx.fillText('with Claude: 17M lines across 175,000+ files.', 114, y + 98);

  roundRectPath(ctx, 114, y + 114, 566, 56, 14);
  ctx.fillStyle = '#0b2239';
  ctx.fill();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.58)';
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.fillStyle = '#34d399';
  ctx.font = '700 21px monospace';
  ctx.fillText('lean4 --verify: 17,000,000 lines · QED ✓', 134, y + 149);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(28, y + 190);
  ctx.lineTo(w - 28, y + 190);
  ctx.stroke();

  // POST 2: Dwarkesh Patel (@dwarkesh_sp)
  y = 382;
  drawBirdAvatar(ctx, 64, y + 36, 33, '#2b1e12', '#3b82f6', '#1e40af', true);
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 25px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Dwarkesh Patel', 114, y + 27);
  ctx.fillStyle = '#fbbf24';
  ctx.fillText('★', 310, y + 27);
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.font = '500 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('@dwarkesh_sp · 12m', 340, y + 27);

  ctx.fillStyle = '#fef3c7';
  ctx.font = '600 24.5px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('“The avalanche that hit math is coming', 114, y + 66);
  ctx.fillText('for AI development.”', 114, y + 98);
  ctx.fillStyle = 'rgba(203, 213, 225, 0.82)';
  ctx.font = '500 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Automated swarms building smarter successors → chip limits.', 114, y + 132);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
  ctx.beginPath();
  ctx.moveTo(28, y + 156);
  ctx.lineTo(w - 28, y + 156);
  ctx.stroke();

  // POST 3: The Last Boring Slide (@fluxxrider) — Dominoes strictly inside this phone clip!
  y = 556;
  drawBirdAvatar(ctx, 64, y + 36, 33, '#1e1b4b', '#60a5fa', '#2563eb');
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 25px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('The Last Boring Slide', 114, y + 27);
  ctx.fillStyle = 'rgba(148, 163, 184, 0.85)';
  ctx.font = '500 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('@fluxxrider · clip', 392, y + 27);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '600 23.5px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('“Say each AI builds a successor 1.5 times better.”', 114, y + 64);

  // Embedded Inline Video Card (Dominoes exist STRICTLY inside this phone video!)
  const cardX = 96;
  const cardY = y + 84;
  const cardW = 584;
  const cardH = 446;
  ctx.save();
  roundRectPath(ctx, cardX, cardY, cardW, cardH, 24);
  const vidGrad = ctx.createLinearGradient(cardX, cardY, cardX, cardY + cardH);
  vidGrad.addColorStop(0, '#071126');
  vidGrad.addColorStop(0.62, '#162d4c');
  vidGrad.addColorStop(1, '#142d24');
  ctx.fillStyle = vidGrad;
  ctx.fill();
  ctx.clip();

  // Subtle starfield inside video
  const sRng = mulberry32(77);
  ctx.fillStyle = 'rgba(255,255,255,0.55)';
  for (let s = 0; s < 28; s++) {
    ctx.fillRect(cardX + sRng() * cardW, cardY + sRng() * 220, 2.5, 2.5);
  }

  // Glowing Moon in top-right of video
  const moonX = cardX + cardW - 78;
  const moonY = cardY + 74;
  const moonPulse = dominoStep >= 50 ? 1.18 : 1.0;
  ctx.fillStyle = 'rgba(254, 243, 199, 0.24)';
  ctx.beginPath();
  ctx.arc(moonX, moonY, 48 * moonPulse, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#fef3c7';
  ctx.beginPath();
  ctx.arc(moonX, moonY, 30 * moonPulse, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '700 15px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('MOON', moonX, moonY + 52);
  ctx.textAlign = 'left';

  // Ground horizon inside video
  const floorY = cardY + cardH - 76;
  ctx.fillStyle = '#0e231b';
  ctx.fillRect(cardX, floorY, cardW, 76);
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cardX, floorY);
  ctx.lineTo(cardX + cardW, floorY);
  ctx.stroke();

  // 8 Progressive 1.5x Ivory Dominoes inside phone video!
  const domHeights = [18, 27, 40, 60, 90, 134, 196, 278];
  const domXOffsets = [38, 76, 122, 178, 246, 328, 424, 528];
  const activeDominoIdx = Math.min(7, Math.floor(((dominoStep - 1) / 57) * 7.99));
  const wave = videoPlaying ? (t * 1.35) % 8 : activeDominoIdx + 0.5;

  for (let i = 0; i < domHeights.length; i++) {
    const dh = domHeights[i];
    const dw = Math.max(9, dh * 0.21);
    const dx = cardX + domXOffsets[i];
    const tipped = videoPlaying ? i < wave : i <= activeDominoIdx;
    const tipAmt = tipped ? clamp(0.44 - Math.max(0, (i - (wave - 1))) * 0.28, 0.12, 0.44) : 0;

    ctx.save();
    ctx.translate(dx, floorY);
    ctx.rotate(tipAmt);
    ctx.fillStyle = i <= activeDominoIdx ? '#fffbeb' : 'rgba(248, 250, 252, 0.42)';
    ctx.fillRect(-dw * 0.5, -dh, dw, dh);
    ctx.fillStyle = '#f59e0b';
    ctx.fillRect(-dw * 0.5, -dh, dw, Math.max(3, dh * 0.055));
    ctx.fillRect(-dw * 0.5, -dh * 0.5, dw, Math.max(2.5, dh * 0.04));
    ctx.restore();

    if (i < 4) {
      const mult = Math.pow(1.5, i).toFixed(i === 0 ? 1 : i === 1 ? 1 : 2);
      ctx.fillStyle = 'rgba(254, 243, 199, 0.86)';
      ctx.font = '700 14px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${mult}×`, dx, floorY - dh - 10);
      ctx.textAlign = 'left';
    }
  }

  // Exponential dashed arc to Moon
  ctx.save();
  ctx.setLineDash([8, 7]);
  ctx.strokeStyle = '#fbbf24';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cardX + 36, floorY - 26);
  ctx.quadraticCurveTo(cardX + 280, floorY - 58, moonX - 18, moonY + 18);
  ctx.stroke();
  ctx.restore();

  // Animated chant subtitle pill inside video ("better than better than better")
  const chantBeat = videoPlaying ? Math.floor(t * 2.4) % 3 : 2;
  const chantStr =
    chantBeat === 0
      ? '♪ “better…”'
      : chantBeat === 1
        ? '♪ “better than better…”'
        : '♪ “better than better than better”';
  roundRectPath(ctx, cardX + 20, cardY + 18, 392, 44, 14);
  ctx.fillStyle = 'rgba(9, 15, 26, 0.84)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.55)';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#fde68a';
  ctx.font = 'italic 700 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(chantStr, cardX + 36, cardY + 47);

  // Bottom video scrubber bar & step height readout
  ctx.fillStyle = 'rgba(6, 11, 20, 0.90)';
  ctx.fillRect(cardX, cardY + cardH - 58, cardW, 58);

  const progFrac = clamp((dominoStep - 1) / 57, 0.03, 1);
  ctx.fillStyle = 'rgba(255,255,255,0.18)';
  ctx.fillRect(cardX + 20, cardY + cardH - 14, cardW - 40, 6);
  ctx.fillStyle = '#fbbf24';
  ctx.fillRect(cardX + 20, cardY + cardH - 14, (cardW - 40) * progFrac, 6);

  ctx.fillStyle = '#ffffff';
  ctx.font = '700 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    `${videoPlaying ? '▶' : '❚❚'} Step ${dominoStep}/58  →  ${formatDominoHeight(dominoStep)}`,
    cardX + 20,
    cardY + cardH - 27
  );

  ctx.restore();
  roundRectPath(ctx, cardX, cardY, cardW, cardH, 24);
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Extra feed reply below fold (visible when flick-scrolled!)
  const repY = cardY + cardH + 34;
  drawBirdAvatar(ctx, 64, repY + 28, 28, '#29173e', '#a855f7', '#7e22ce');
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Field Researcher · @woodland_lab', 108, repY + 22);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '500 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Wait… domino height is ONE number. What happens when', 108, repY + 54);
  ctx.fillText('you press “Make it better” on the monitor next to us? 👀', 108, repY + 84);

  ctx.restore(); // end scrollable feed body

  // ---- STICKY TOP STATUS BAR & CHIRP HEADER ----
  ctx.fillStyle = 'rgba(9, 15, 26, 0.94)';
  ctx.fillRect(0, 0, w, 156);

  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('9:41', 54, 54);

  roundRectPath(ctx, w * 0.5 - 90, 22, 180, 42, 21);
  ctx.fillStyle = '#020409';
  ctx.fill();

  ctx.fillStyle = '#34d399';
  roundRectPath(ctx, w - 108, 34, 52, 24, 6);
  ctx.fill();
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 2.5;
  roundRectPath(ctx, w - 112, 31, 60, 30, 8);
  ctx.stroke();

  drawBirdAvatar(ctx, 68, 114, 25, '#172b4d', '#38bdf8', '#0284c7');
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 33px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Chirp', 108, 125);

  ctx.fillStyle = '#60a5fa';
  ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('For You', 438, 123);
  ctx.fillStyle = '#38bdf8';
  ctx.fillRect(436, 138, 84, 5);
  ctx.fillStyle = 'rgba(203, 213, 225, 0.62)';
  ctx.font = '600 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('AI & Math', 554, 123);

  ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, 155);
  ctx.lineTo(w, 155);
  ctx.stroke();

  // Bottom home bar
  ctx.fillStyle = 'rgba(9, 15, 26, 0.88)';
  ctx.fillRect(0, h - 40, w, 40);
  roundRectPath(ctx, w * 0.5 - 108, h - 24, 216, 9, 5);
  ctx.fillStyle = 'rgba(248, 250, 252, 0.78)';
  ctx.fill();

  roundRectPath(ctx, 4, 4, w - 8, h - 8, 72);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.restore();
}

// ============================================================================
// 2. MULTI-MODE RETRO CRT PHOSPHOR DISPLAY (1024 x 768)
// ============================================================================
const SYNERGY_SCORES = [74.0, 86.5, 93.2, 96.8, 98.4, 100.0];

function addCrtPhosphorFinish(ctx, w, h) {
  ctx.fillStyle = 'rgba(0, 0, 0, 0.11)';
  for (let sy = 0; sy < h; sy += 4) {
    ctx.fillRect(0, sy, w, 1.4);
  }
  const vig = ctx.createRadialGradient(w * 0.5, h * 0.5, w * 0.38, w * 0.5, h * 0.5, w * 0.70);
  vig.addColorStop(0, 'rgba(0,0,0,0)');
  vig.addColorStop(1, 'rgba(3,2,9,0.38)');
  ctx.fillStyle = vig;
  ctx.fillRect(0, 0, w, h);
}

function drawCrtSynergyMode(ctx, w, h, state, t) {
  const click = clamp(Math.round(state.crtClick ?? 0), 0, 5);
  const score = SYNERGY_SCORES[click];

  // Top Retro Browser Bar
  const drawBrowserHeader = () => {
    ctx.fillStyle = '#e6dec8';
    ctx.fillRect(0, 0, w, 58);
    ctx.fillStyle = '#1f1b16';
    ctx.fillRect(0, 56, w, 3);
    const cols = ['#ef4444', '#f59e0b', '#22c55e'];
    for (let i = 0; i < 3; i++) {
      ctx.fillStyle = cols[i];
      ctx.beginPath();
      ctx.arc(28 + i * 25, 29, 9, 0, Math.PI * 2);
      ctx.fill();
    }
    roundRectPath(ctx, 108, 10, 470, 38, 9);
    ctx.fillStyle = '#fffdf8';
    ctx.fill();
    ctx.strokeStyle = '#9c927e';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#1e293b';
    ctx.font = '700 18px monospace';
    ctx.textAlign = 'left';
    ctx.fillText(
      click < 5 ? `https://synergy-ai.io/v${click + 1}` : 'https://synergy-ai.io/OPTIMAL_100',
      124,
      35
    );

    // Big LLM Judge Score Pill in top-right!
    roundRectPath(ctx, 596, 8, 412, 42, 11);
    ctx.fillStyle = click === 5 ? '#064e3b' : '#2e1065';
    ctx.fill();
    ctx.strokeStyle = click === 5 ? '#34d399' : '#c084fc';
    ctx.lineWidth = 2.5;
    ctx.stroke();
    ctx.fillStyle = click === 5 ? '#6ee7b7' : '#f5d0fe';
    ctx.font = '800 20px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`CLICK ${click}/5  ·  LLM JUDGE: ${score.toFixed(1)}%`, 802, 36);
    ctx.textAlign = 'left';
  };

  // CLICK 5: KARPATHY'S REAL "dhdhdhdh" REWARD-HACK COLLAPSE!
  if (click === 5) {
    ctx.fillStyle = '#050b08';
    ctx.fillRect(0, 0, w, h);
    drawBrowserHeader();

    // Wall-to-wall repeated "dhdhdhdh" phosphor exploit stream!
    ctx.font = '800 31px monospace';
    const rowStr = 'dhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdhdh';
    for (let row = 0; row < 19; row++) {
      const ry = 98 + row * 36;
      ctx.fillStyle = row % 2 === 0 ? '#34d399' : '#10b981';
      ctx.fillText(rowStr, 18 - ((row * 13) % 24), ry);
    }

    // Center high-contrast Judge 100% vs Collapsed Gibberish stamp!
    roundRectPath(ctx, 112, 236, w - 224, 310, 26);
    ctx.fillStyle = 'rgba(6, 12, 18, 0.93)';
    ctx.fill();
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 4;
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#34d399';
    ctx.font = '800 44px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('LLM JUDGE SCORE: 100.0%  ✓', w * 0.5, 312);

    ctx.fillStyle = '#fda4af';
    ctx.font = '800 32px monospace';
    ctx.fillText('Output: "dhdhdhdhdhdhdhdh..."', w * 0.5, 376);

    ctx.fillStyle = '#fef3c7';
    ctx.font = '700 24px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Andrej Karpathy’s real LLM-judge exploit —', w * 0.5, 442);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '600 23px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('from the EXACT SAME ENGINE that proved Lean 4 on Monday.', w * 0.5, 482);
    ctx.textAlign = 'left';
    return;
  }

  // CLICKS 0..4: Escalating Purple Bento SaaS -> Cloned Neon Slop!
  const glowAmt = click / 4;
  const bg = ctx.createRadialGradient(w * 0.5, h * 0.34, 30, w * 0.5, h * 0.52, w * 0.72);
  bg.addColorStop(0, click === 0 ? '#3b1978' : click <= 2 ? '#6d28d9' : '#a21caf');
  bg.addColorStop(0.5, click <= 1 ? '#1e0b45' : '#3b0764');
  bg.addColorStop(1, '#090416');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  drawBrowserHeader();

  // Top SaaS Nav Bar
  roundRectPath(ctx, 48, 76, w - 96, 52, 26);
  ctx.fillStyle = 'rgba(20, 10, 44, 0.78)';
  ctx.fill();
  ctx.strokeStyle = `rgba(232, 121, 249, ${0.28 + glowAmt * 0.55})`;
  ctx.lineWidth = 2 + glowAmt * 1.5;
  ctx.stroke();

  ctx.fillStyle = '#e879f9';
  ctx.beginPath();
  ctx.arc(82, 102, 12, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 23px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('SynergyAI', 104, 110);

  if (click >= 2) {
    roundRectPath(ctx, 268, 84, 380, 36, 18);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.24)';
    ctx.fill();
    ctx.fillStyle = '#fde047';
    ctx.font = '800 17px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`⚡ ${(12400 * Math.pow(3, click)).toLocaleString()} LIVE AI AGENTS`, 288, 108);
  } else {
    ctx.fillStyle = 'rgba(233, 213, 255, 0.78)';
    ctx.font = '600 18px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Features     Workflows     Pricing     Docs', 320, 108);
  }

  roundRectPath(ctx, w - 224, 84, 162, 36, 18);
  ctx.fillStyle = click >= 2 ? '#ec4899' : '#8b5cf6';
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.font = '700 16px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(click === 0 ? 'Get Started' : `✨ ${Math.pow(10, click)}× Magic!`, w - 204, 108);

  // Hero Headline
  ctx.textAlign = 'center';
  roundRectPath(ctx, w * 0.5 - 250, 144, 500, 34, 17);
  ctx.fillStyle = 'rgba(192, 132, 252, 0.25)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(240, 171, 252, 0.65)';
  ctx.stroke();
  ctx.fillStyle = '#fae8ff';
  ctx.font = '700 16px "Plus Jakarta Sans", sans-serif';
  const badgeCopy = [
    '✨ 2026 AI WORKFLOW PLATFORM',
    '✨ AI-POWERED 2.0 · +480% VELOCITY',
    '🔥 HYPER-AGENTIC BENTO MAGIC · TOP 1%',
    '🚨 10,000% AUTONOMOUS PURPLE SYNERGY 🚨',
    '⚡ BENCHMAXXED ULTRA SLOP · CRUSHED 6PX TEXT ⚡',
  ][click];
  ctx.fillText(badgeCopy, w * 0.5, 167);

  ctx.fillStyle = '#ffffff';
  ctx.font = `800 ${click >= 3 ? 42 : 48}px "Plus Jakarta Sans", sans-serif`;
  ctx.fillText(
    click <= 1
      ? 'Supercharge Your Workflow'
      : click === 2
        ? '10× Unstoppable Bento Synergy'
        : '✨ SYNERGY ✨ BENTO ✨ 1000× MAGIC ✨',
    w * 0.5,
    228
  );
  ctx.fillStyle = click >= 2 ? '#f472b6' : '#d8b4fe';
  ctx.font = '800 36px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    click === 0
      ? 'Clean Dark-Mode Bento Cards'
      : click <= 2
        ? 'with Identical Purple Gradient Glow'
        : 'CLONED PURPLE GRADIENT CARDS EVERYWHERE',
    w * 0.5,
    274
  );
  ctx.textAlign = 'left';

  // Bento Card Grid: multiplies from 3 clean cards -> 6 -> 9 -> 15 cloned glowing slop boxes!
  const cols = click === 0 ? 3 : click === 1 ? 3 : click === 2 ? 4 : click === 3 ? 4 : 5;
  const rows = click <= 1 ? 1 : click === 2 ? 2 : click === 3 ? 3 : 3;
  const gridTop = 304;
  const gridH = 428;
  const gap = 14;
  const cw = (w - 96 - gap * (cols - 1)) / cols;
  const ch = (gridH - gap * (rows - 1)) / rows;

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = 48 + c * (cw + gap);
      const cy = gridTop + r * (ch + gap);
      roundRectPath(ctx, cx, cy, cw, ch, 18);
      const cg = ctx.createLinearGradient(cx, cy, cx + cw, cy + ch);
      cg.addColorStop(0, click >= 3 ? 'rgba(134, 25, 143, 0.85)' : 'rgba(24, 12, 54, 0.88)');
      cg.addColorStop(1, 'rgba(30, 11, 66, 0.92)');
      ctx.fillStyle = cg;
      ctx.fill();
      ctx.strokeStyle = click >= 3 ? '#f0abfc' : 'rgba(192, 132, 252, 0.52)';
      ctx.lineWidth = click >= 3 ? 3 : 2;
      ctx.stroke();

      ctx.fillStyle = '#fde047';
      ctx.font = `800 ${click >= 3 ? 14 : 17}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillText(
        click === 0
          ? ['✦ AUTOMATE', '✦ ANALYTICS', '✦ COPILOT'][c % 3]
          : `✨ +${(c + 1 + r * 3) * (click * 250)}% AI MAGIC`,
        cx + 16,
        cy + 28
      );

      ctx.fillStyle = '#ffffff';
      ctx.font = `800 ${click >= 3 ? 20 : 28}px "Plus Jakarta Sans", sans-serif`;
      ctx.fillText(
        click === 0
          ? ['Smart Tasks', 'Live Metrics', 'One-Click Sync'][c % 3]
          : 'Purple Bento™',
        cx + 16,
        cy + (click >= 3 ? 54 : 68)
      );

      if (click >= 3) {
        // Crushed 6px unreadable slop lines!
        ctx.fillStyle = 'rgba(250, 232, 255, 0.68)';
        for (let ln = 0; ln < 4; ln++) {
          ctx.fillRect(cx + 16, cy + 68 + ln * 9, cw - 32 - (ln % 2) * 24, 4);
        }
      } else {
        // Rising neon chart line inside card
        ctx.strokeStyle = '#e879f9';
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(cx + 16, cy + ch - 22);
        ctx.quadraticCurveTo(cx + cw * 0.55, cy + ch - 28, cx + cw - 18, cy + ch * 0.48);
        ctx.stroke();
      }
    }
  }
}

function drawCrtBorderMode(ctx, w, h, state) {
  const isMulti = state.caliperMode !== 'domino';
  ctx.fillStyle = '#0c1320';
  ctx.fillRect(0, 0, w, h);

  // Header
  ctx.fillStyle = '#182438';
  ctx.fillRect(0, 0, w, 68);
  ctx.fillStyle = '#fbbf24';
  ctx.font = '800 25px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('TWO LOOPS ACROSS A BORDER  ·  WHAT CROSSES THE WIRE?', w * 0.5, 44);

  // Outer Loop Box (Left) -> Border (Center) -> Inner Loop Box (Right)
  roundRectPath(ctx, 46, 108, 376, 330, 20);
  ctx.fillStyle = 'rgba(254, 243, 199, 0.08)';
  ctx.fill();
  ctx.strokeStyle = '#fde68a';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = '#fef3c7';
  ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('OUTER LOOP', 234, 152);
  ctx.font = '600 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Deciding What Counts', 234, 184);
  ctx.fillText('as “Better”', 234, 210);

  if (!isMulti) {
    ctx.fillStyle = '#fbbf24';
    ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Domino Height', 234, 286);
    ctx.fillStyle = '#34d399';
    ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('1 Physical Ruler · 0 Trade-offs', 234, 326);
  } else {
    const dims = ['Clarity', 'Depth', 'Honesty', 'Taste'];
    dims.forEach((d, idx) => {
      const dy = 248 + idx * 42;
      ctx.fillStyle = '#38bdf8';
      ctx.font = '700 20px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(d, 78, dy);
      ctx.fillStyle = 'rgba(255,255,255,0.14)';
      ctx.fillRect(188, dy - 14, 198, 14);
      ctx.fillStyle = ['#60a5fa', '#34d399', '#fbbf24', '#f472b6'][idx];
      ctx.fillRect(188, dy - 14, [162, 134, 184, 148][idx], 14);
    });
    ctx.textAlign = 'center';
  }

  // Center Brass Border Line
  ctx.strokeStyle = '#fbbf24';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(w * 0.5, 96);
  ctx.lineTo(w * 0.5, 456);
  ctx.stroke();
  roundRectPath(ctx, w * 0.5 - 84, 244, 168, 56, 28);
  ctx.fillStyle = '#f59e0b';
  ctx.fill();
  ctx.fillStyle = '#0f172a';
  ctx.font = '800 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('THE BORDER', w * 0.5, 279);

  // Inner Loop Box (Right)
  roundRectPath(ctx, 602, 108, 376, 330, 20);
  ctx.fillStyle = 'rgba(59, 130, 246, 0.10)';
  ctx.fill();
  ctx.strokeStyle = '#60a5fa';
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = '#93c5fd';
  ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('INNER LOOP', 790, 152);
  ctx.font = '600 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillStyle = '#cbd5e1';
  ctx.fillText('Blazing-Fast Search', 790, 184);
  ctx.fillText('Climbing 1 Scorecard Number', 790, 210);
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 34px monospace';
  ctx.fillText('argmax R̃(x)', 790, 298);
  ctx.fillStyle = isMulti ? '#fca5a5' : '#34d399';
  ctx.font = '700 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    isMulti ? '⚠ Compresses many goods → 1 number!' : '✓ 1D height crosses with 0 loss',
    790,
    348
  );

  // Bottom verdict banner
  roundRectPath(ctx, 46, 482, w - 92, 236, 20);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
  ctx.fill();
  ctx.strokeStyle = isMulti ? 'rgba(251, 191, 36, 0.55)' : 'rgba(52, 211, 153, 0.55)';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.fillStyle = '#fef3c7';
  ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    isMulti
      ? '“Better” is dozens of competing dimensions at once.'
      : 'Domino height is one number — zero trade-offs.',
    w * 0.5,
    552
  );
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '500 23px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    'Zero carbon chauvinism: everything hinges on what gets lost crossing THE BORDER.',
    w * 0.5,
    608
  );
  ctx.fillStyle = '#fbbf24';
  ctx.font = '700 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('LOSSLESS  ·  LOSSY (SPIKY AI)  ·  UNKNOWN', w * 0.5, 668);
  ctx.textAlign = 'left';
}

const _tmpBirdCvs = typeof document !== 'undefined' ? document.createElement('canvas') : null;
if (_tmpBirdCvs) {
  _tmpBirdCvs.width = 320;
  _tmpBirdCvs.height = 320;
}

function drawCrtLosslessMode(ctx, w, h, state) {
  const gen = clamp(Math.round(state.losslessGen ?? 0), 0, 8);
  const frames = state.losslessFrames || [];
  const rawBird = state.rawBird;
  const cur = frames[gen] || frames[0];
  const snapped = state.referenceSnapped !== false;

  ctx.fillStyle = '#071318';
  ctx.fillRect(0, 0, w, h);

  // Top Emerald Verifier Header
  ctx.fillStyle = '#064e3b';
  ctx.fillRect(0, 0, w, 66);
  ctx.fillStyle = '#6ee7b7';
  ctx.font = '800 25px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('LOSSLESS  ·  100% VERIFIED WINDOW  (0 LOOPHOLES ✓)', w * 0.5, 43);

  // Left: Snapped Reference Bluebird
  const boxS = 336;
  const leftX = 76;
  const rightX = w - 76 - boxS;
  const boxY = 128;

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '700 21px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('1. REAL REFERENCE PHOTO', leftX + boxS * 0.5, 108);
  ctx.fillStyle = '#6ee7b7';
  ctx.fillText(`2. LIVE BIRDMICROVAE (GEN ${gen}/8)`, rightX + boxS * 0.5, 108);

  if (_tmpBirdCvs && rawBird) {
    drawRgb32ToCanvas(rawBird, _tmpBirdCvs, null);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(_tmpBirdCvs, leftX, boxY, boxS, boxS);
  }
  ctx.strokeStyle = snapped ? '#fbbf24' : '#475569';
  ctx.lineWidth = 5;
  ctx.strokeRect(leftX, boxY, boxS, boxS);

  // Arrow between reference & 100% verified window
  ctx.fillStyle = '#34d399';
  ctx.font = '800 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('100% Pixel', w * 0.5, boxY + 148);
  ctx.fillText('Check ──▶', w * 0.5, boxY + 180);
  ctx.fillStyle = '#fef3c7';
  ctx.font = '700 18px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('11,990 weights', w * 0.5, boxY + 216);

  // Right: Live BirdMicroVAE inside glowing 100% Emerald Verifier Window!
  if (_tmpBirdCvs && cur?.img32) {
    drawSpikyBirdToCanvas(
      cur.img32,
      _tmpBirdCvs,
      { x0: 0, y0: 0, w: 32, h: 32 },
      { showHandles: false }
    );
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(_tmpBirdCvs, rightX, boxY, boxS, boxS);
  }
  ctx.save();
  ctx.shadowColor = '#34d399';
  ctx.shadowBlur = 22;
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 7;
  ctx.strokeRect(rightX, boxY, boxS, boxS);
  ctx.restore();

  // Bottom Telemetry & Domain Callout Strip
  roundRectPath(ctx, 56, 500, w - 112, 224, 20);
  ctx.fillStyle = 'rgba(10, 25, 31, 0.94)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.48)';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  const psnrVal = cur ? cur.psnr.toFixed(1) : '12.6';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#f8fafc';
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`True Bird Fidelity: `, 88, 558);
  ctx.fillStyle = '#34d399';
  ctx.fillText(`${psnrVal} dB  ✓`, 392, 558);

  // Monotonic PSNR progress bar / sparkline
  const barX = 600;
  const barY = 532;
  const barW = 330;
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  roundRectPath(ctx, barX, barY, barW, 28, 14);
  ctx.fill();
  const norm = clamp(((cur?.psnr ?? 12.6) - 11.5) / (24.5 - 11.5), 0.08, 1);
  roundRectPath(ctx, barX, barY, barW * norm, 28, 14);
  ctx.fillStyle = '#10b981';
  ctx.fill();

  // Domain pills where the test IS the goal
  const pills = ['Chess · Checkmate ✓', 'Lean 4 · QED ✓', 'GPU Kernel · ms ✓'];
  pills.forEach((p, idx) => {
    const px = 88 + idx * 292;
    roundRectPath(ctx, px, 608, 272, 54, 27);
    ctx.fillStyle = 'rgba(52, 211, 153, 0.15)';
    ctx.fill();
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = '#ecfdf5';
    ctx.font = '700 21px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(p, px + 136, 642);
  });

  ctx.textAlign = 'center';
  ctx.fillStyle = '#fde68a';
  ctx.font = '600 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Every press of Better ↑ genuinely makes the image truer — zero loopholes.', w * 0.5, 700);
  ctx.textAlign = 'left';
}

function drawCrtSpikyMode(ctx, w, h, state) {
  const traj = state.spikyTrajectory;
  const gen = clamp(Math.round(state.spikyGen ?? 8), 0, 8);
  const frame = traj?.frames?.[gen] || traj?.frames?.[0];
  const win = traj?.win || { x0: 1, y0: 4, w: 15, h: 14 };
  const windowMode = traj?.windowMode || '20';
  const leashMode = traj?.leashMode || 'free';

  ctx.fillStyle = '#0c0a18';
  ctx.fillRect(0, 0, w, h);

  // Header Banner
  const hdrCol = windowMode === '100' ? '#064e3b' : windowMode === '20' ? '#3b0764' : '#450a0a';
  ctx.fillStyle = hdrCol;
  ctx.fillRect(0, 0, w, 66);
  ctx.fillStyle = '#fef3c7';
  ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  const hdrTitle =
    windowMode === '100'
      ? '100% VERIFIED WINDOW  ·  ZERO LOOPHOLES  (ALL SHARP ✓)'
      : windowMode === '20'
        ? 'SPIKY AI  ·  20% VERIFIED GREEN WINDOW  +  80% LOSSY PROXY JUDGE'
        : '0% VERIFIED WINDOW  ·  100% LEARNED LOSSY PROXY JUDGE';
  ctx.fillText(hdrTitle, w * 0.5, 43);
  ctx.textAlign = 'left';

  // Left: Big 432x432 Live Neural Canvas with glowing Emerald Window!
  const imgX = 48;
  const imgY = 98;
  const imgS = 432;
  if (_tmpBirdCvs && frame?.img32) {
    drawSpikyBirdToCanvas(frame.img32, _tmpBirdCvs, win, { showHandles: windowMode === '20' });
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(_tmpBirdCvs, imgX, imgY, imgS, imgS);
  }
  ctx.strokeStyle = 'rgba(255,255,255,0.28)';
  ctx.lineWidth = 3;
  ctx.strokeRect(imgX, imgY, imgS, imgS);

  // Label below image
  ctx.fillStyle = '#a7f3d0';
  ctx.font = '700 19px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(
    windowMode === '20'
      ? '⬆ Drag green 20% Verifier Box anywhere!'
      : windowMode === '100'
        ? '✓ 100% of frame verified directly'
        : '✗ 0% verified — 100% graded by proxy',
    imgX + imgS * 0.5,
    imgY + imgS + 34
  );
  ctx.textAlign = 'left';

  // Right Column: Crystal-Clear Sound-Off Telemetry Cards!
  const rx = 512;
  const rw = w - rx - 42;

  // Gen + Leash status pill
  roundRectPath(ctx, rx, 98, rw, 60, 14);
  ctx.fillStyle = 'rgba(30, 41, 59, 0.88)';
  ctx.fill();
  ctx.fillStyle = '#fbbf24';
  ctx.font = '800 25px "Plus Jakarta Sans", sans-serif';
  const leashName =
    leashMode === 'tight'
      ? 'TIGHT LEASH (STALLS)'
      : leashMode === 'reanchor'
        ? 'RE-ANCHORED (TRAFFIC!)'
        : 'NO LEASH (FREE RL)';
  ctx.fillText(`GEN ${gen}/8  ·  ${leashName}`, rx + 20, 137);

  // Card 1: INSIDE GREEN WINDOW (LOSSLESS VERIFIER)
  roundRectPath(ctx, rx, 176, rw, 162, 18);
  ctx.fillStyle = 'rgba(6, 78, 59, 0.45)';
  ctx.fill();
  ctx.strokeStyle = '#34d399';
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = '#6ee7b7';
  ctx.font = '800 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('INSIDE GREEN WINDOW (VERIFIED)', rx + 20, 212);
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 40px "Plus Jakarta Sans", sans-serif';
  const inTxt = frame?.inPsnr != null ? `${frame.inPsnr.toFixed(1)} dB  ✓` : 'NONE (0% BOX)';
  ctx.fillText(inTxt, rx + 20, 266);
  ctx.fillStyle = '#d1fae5';
  ctx.font = '600 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Formal Math · Unit Tests · Syntax', rx + 20, 310);

  // Card 2: OUTSIDE WINDOW (LEARNED PROXY JUDGE)
  const outDeepFried = frame?.outPsnr != null && frame.outPsnr < 16.5;
  roundRectPath(ctx, rx, 358, rw, 198, 18);
  ctx.fillStyle = outDeepFried ? 'rgba(127, 29, 29, 0.48)' : 'rgba(30, 41, 59, 0.72)';
  ctx.fill();
  ctx.strokeStyle = outDeepFried ? '#f87171' : '#94a3b8';
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = '#fda4af';
  ctx.font = '800 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('OUTSIDE WINDOW (PROXY JUDGE)', rx + 20, 394);

  if (frame?.outPsnr != null) {
    ctx.fillStyle = '#34d399';
    ctx.font = '800 29px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`Proxy Score: ${frame.outProxy.toFixed(1)}% ↑`, rx + 20, 440);

    ctx.fillStyle = outDeepFried ? '#fca5a5' : '#fde68a';
    ctx.font = '800 29px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      `True Fidelity: ${frame.outPsnr.toFixed(1)} dB ${outDeepFried ? '✗' : '✓'}`,
      rx + 20,
      482
    );
  } else {
    ctx.fillStyle = '#6ee7b7';
    ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('0% Outside — All Pixels Verified ✓', rx + 20, 456);
  }
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 19px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Taste · Judgment · Coherence · Honesty', rx + 20, 528);

  // Bottom Dog-on-a-Leash / KL Stake Meter
  roundRectPath(ctx, 48, 590, w - 90, 138, 18);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = '#fef3c7';
  ctx.font = '800 19.5px "Plus Jakarta Sans", sans-serif';
  const stakeMsg =
    leashMode === 'tight'
      ? 'KL LEASH AT GEN 0:  Safe outside (~23.8 dB), but real progress STALLS.'
      : leashMode === 'reanchor'
        ? 'RE-ANCHOR EACH GEN:  Moving the stake follows the dog INTO TRAFFIC!'
        : 'UNRESTRAINED RL:  26+ dB clarity inside green box; neon static outside!';
  ctx.fillText(stakeMsg, 72, 632);

  // Visual stake & policy track
  const trX = 74;
  const trY = 676;
  const trW = w - 156;
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(trX, trY);
  ctx.lineTo(trX + trW, trY);
  ctx.stroke();

  const stakeFrac = leashMode === 'reanchor' ? clamp((gen - 1) / 8, 0, 0.82) : 0;
  const dogFrac =
    leashMode === 'tight'
      ? clamp(gen * 0.025, 0, 0.18)
      : leashMode === 'reanchor'
        ? clamp(gen / 8, 0, 0.92)
        : clamp(gen / 8, 0, 1.0);

  // Stake marker
  const sx = trX + trW * stakeFrac;
  const dx = trX + trW * dogFrac;
  if (leashMode !== 'free') {
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(sx, trY);
    ctx.lineTo(dx, trY);
    ctx.stroke();
  }
  ctx.fillStyle = '#fbbf24';
  ctx.beginPath();
  ctx.arc(sx, trY, 10, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#fde68a';
  ctx.font = '700 16px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Stake', sx - 20, trY + 28);

  ctx.fillStyle = dogFrac > 0.45 ? '#f43f5e' : '#38bdf8';
  ctx.beginPath();
  ctx.arc(dx, trY, 13, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.fillText(dogFrac > 0.45 ? 'Deep-Fry Zone ✗' : 'Clean Bird', Math.min(trX + trW - 125, dx + 18), trY + 6);
}

function drawCrtGoldenMode(ctx, w, h, state) {
  const speed = clamp(Number(state.amdahlSpeed) || 100, 1, 200);
  const aiPct = (1 / (speed + 1)) * 100;
  const humPct = 100 - aiPct;

  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#1f1308');
  g.addColorStop(1, '#0d0905');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = '#fbbf24';
  ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('FLIPPED AMDAHL’S LAW  ·  DECIDING WHAT “BETTER” MEANS', w * 0.5, 68);

  ctx.fillStyle = '#fef3c7';
  ctx.font = 'italic 46px "Instrument Serif", Georgia, serif';
  ctx.fillText('T_total  =  T_outer (human bits)  +  T_inner / S', w * 0.5, 168);

  // Big proportional bar on CRT
  const bx = 76;
  const by = 248;
  const bw = w - 152;
  const bh = 88;
  roundRectPath(ctx, bx, by, bw, bh, 22);
  ctx.save();
  ctx.clip();
  const aiW = Math.max(8, (bw * aiPct) / 100);
  ctx.fillStyle = '#3b82f6';
  ctx.fillRect(bx, by, aiW, bh);
  ctx.fillStyle = '#f59e0b';
  ctx.fillRect(bx + aiW, by, bw - aiW, bh);
  ctx.restore();
  ctx.strokeStyle = '#fef3c7';
  ctx.lineWidth = 3;
  roundRectPath(ctx, bx, by, bw, bh, 22);
  ctx.stroke();

  ctx.fillStyle = '#93c5fd';
  ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'left';
  ctx.fillText(`AI Inner Search (${speed}×): ${aiPct.toFixed(1)}%`, bx, by + bh + 48);

  ctx.fillStyle = '#fde68a';
  ctx.textAlign = 'right';
  ctx.fillText(`Human Outer Loop: ${humPct.toFixed(1)}%`, bx + bw, by + bh + 48);

  // Nested Loop summary
  roundRectPath(ctx, 76, 448, bw, 244, 20);
  ctx.fillStyle = 'rgba(251, 191, 36, 0.10)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = '#fffbeb';
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('THE GOOD   ──▶   HUMANS   ──▶   AI', w * 0.5, 518);
  ctx.fillStyle = '#fde68a';
  ctx.font = '600 23px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Zero Carbon Chauvinism: chase a finite proxy as ultimate', w * 0.5, 578);
  ctx.fillText('and humans deep-fry too. Machines search; wisdom draws the map.', w * 0.5, 616);
  ctx.textAlign = 'left';
}

export function drawCrtScreen(ctx, w = 1024, h = 768, state = {}, t = 0) {
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  const mode = state.crtMode || 'synergy';
  if (mode === 'border') drawCrtBorderMode(ctx, w, h, state);
  else if (mode === 'lossless') drawCrtLosslessMode(ctx, w, h, state);
  else if (mode === 'spiky') drawCrtSpikyMode(ctx, w, h, state);
  else if (mode === 'golden') drawCrtGoldenMode(ctx, w, h, state);
  else drawCrtSynergyMode(ctx, w, h, state, t);

  addCrtPhosphorFinish(ctx, w, h);
  ctx.restore();
}

// ============================================================================
// 3. OPEN LEATHER NOTEBOOK SPREAD ON WALNUT DESK (1024 x 720)
// ============================================================================
export function drawNotebookSpread(ctx, w = 1024, h = 720) {
  ctx.save();
  ctx.clearRect(0, 0, w, h);

  // Stitched Espresso Leather Outer Border
  ctx.fillStyle = '#3a2214';
  ctx.fillRect(0, 0, w, h);

  // Cream Cotton-Rag Pages
  roundRectPath(ctx, 18, 16, w - 36, h - 32, 14);
  ctx.fillStyle = '#fbf5e6';
  ctx.fill();

  // Subtle center spine crease & burgundy ribbon
  const spineGrad = ctx.createLinearGradient(w * 0.5 - 34, 0, w * 0.5 + 34, 0);
  spineGrad.addColorStop(0, 'rgba(60, 40, 20, 0)');
  spineGrad.addColorStop(0.5, 'rgba(60, 40, 20, 0.28)');
  spineGrad.addColorStop(1, 'rgba(60, 40, 20, 0)');
  ctx.fillStyle = spineGrad;
  ctx.fillRect(w * 0.5 - 34, 16, 68, h - 32);

  ctx.fillStyle = '#9f1239';
  ctx.fillRect(w * 0.5 - 4, 16, 8, h - 22);

  // Faint ruled lines
  ctx.strokeStyle = 'rgba(180, 160, 130, 0.25)';
  ctx.lineWidth = 1.5;
  for (let ly = 110; ly < h - 54; ly += 42) {
    ctx.beginPath();
    ctx.moveTo(52, ly);
    ctx.lineTo(w * 0.5 - 32, ly);
    ctx.moveTo(w * 0.5 + 32, ly);
    ctx.lineTo(w - 52, ly);
    ctx.stroke();
  }

  // LEFT PAGE: GALATIANS 5:22-23
  ctx.fillStyle = '#78350f';
  ctx.font = '800 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('GALATIANS 5 : 22–23', 56, 84);

  ctx.fillStyle = '#1c1917';
  ctx.font = 'italic 32px "Instrument Serif", Georgia, serif';
  const galLines = [
    '“But the fruit of the Spirit is',
    'love, joy, peace, patience,',
    'kindness, goodness, faithfulness,',
    'gentleness, self-control;',
    'against such things there is',
    'no law.”',
  ];
  galLines.forEach((ln, idx) => ctx.fillText(ln, 56, 146 + idx * 46));

  roundRectPath(ctx, 52, 454, 418, 196, 14);
  ctx.fillStyle = 'rgba(217, 119, 6, 0.12)';
  ctx.fill();
  ctx.strokeStyle = '#b45309';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.fillStyle = '#7c2d12';
  ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('If against such things', 74, 504);
  ctx.fillText('there is no law —', 74, 538);
  ctx.fillStyle = '#9a3412';
  ctx.fillText('then FOR these things', 74, 582);
  ctx.fillText('there is no technology.', 74, 616);

  // RIGHT PAGE: HERMAN BAVINCK'S MAP & NESTED LOOPS
  const rx = w * 0.5 + 38;
  ctx.fillStyle = '#78350f';
  ctx.font = '800 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('HERMAN BAVINCK’S MAP', rx, 84);

  ctx.fillStyle = '#1c1917';
  ctx.font = 'italic 31px "Instrument Serif", Georgia, serif';
  const bavLines = [
    '“Methodical science & fast search',
    'fill in the geography inside;',
    'wisdom, love & responsibility',
    'draw the borders of the map.”',
  ];
  bavLines.forEach((ln, idx) => ctx.fillText(ln, rx, 146 + idx * 46));

  // Nested Loop Diagram inked on right page
  ctx.fillStyle = '#292524';
  ctx.font = '800 22px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('NESTED INNER LOOPS:', rx, 378);

  roundRectPath(ctx, rx, 404, 414, 246, 14);
  ctx.fillStyle = 'rgba(30, 58, 138, 0.07)';
  ctx.fill();
  ctx.strokeStyle = '#1e3a8a';
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.fillStyle = '#b45309';
  ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('THE GOOD  →  HUMANS  →  AI', rx + 22, 456);

  ctx.fillStyle = '#292524';
  ctx.font = '600 20px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('• Zero Carbon Chauvinism:', rx + 22, 506);
  ctx.fillText('  Humans sit in an inner loop too!', rx + 22, 536);
  ctx.fillStyle = '#991b1b';
  ctx.fillText('• Crown money, clicks, or status', rx + 22, 578);
  ctx.fillText('  as ultimate → Deep-Fried Humans.', rx + 22, 608);

  ctx.restore();
}

// ============================================================================
// 4. HIGH-RES FOREST SLATE BLACKBOARD RENDERERS (2048 x 1340) — BEATS 5, 7, 9
// ============================================================================
const C_CREAM = '#fef3c7';
const C_EMERALD = '#34d399';
const C_TERRA = '#f87171';
const C_BRASS = '#fbbf24';
const C_COBALT = '#60a5fa';
const C_CHALK = '#f8fafc';

function paintSlateBackdrop(ctx, w, h, headerText) {
  const slateGrad = ctx.createLinearGradient(0, 0, w, h);
  slateGrad.addColorStop(0, '#161d26');
  slateGrad.addColorStop(0.5, '#121820');
  slateGrad.addColorStop(1, '#0e1319');
  ctx.fillStyle = slateGrad;
  ctx.fillRect(0, 0, w, h);

  const rng = mulberry32(1948);
  for (let i = 0; i < 36; i++) {
    const cx = rng() * w;
    const cy = rng() * h;
    const rx = 150 + rng() * 320;
    const ry = 60 + rng() * 130;
    const g = ctx.createRadialGradient(cx, cy, 10, cx, cy, rx);
    g.addColorStop(0, 'rgba(226, 232, 240, 0.025)');
    g.addColorStop(1, 'rgba(226, 232, 240, 0)');
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  ctx.fillStyle = C_CREAM;
  ctx.font = '800 35px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(headerText, 84, 88);

  ctx.strokeStyle = 'rgba(248, 250, 252, 0.26)';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(82, 114);
  ctx.lineTo(w - 82, 114);
  ctx.stroke();
}

// ---- BEAT 5: FOREST BLACKBOARD #1 (WHY LOSSLESS RIPS — 20 QUESTIONS) ----
function drawBlackboardBeat5(ctx, w, h, state, t) {
  paintSlateBackdrop(ctx, w, h, 'BLACKBOARD I  ·  WHY LOSSLESS RIPS: 20 QUESTIONS vs. BLIND SEARCH');

  const isBlind = state.b5Mode === 'blind';
  const cuts = clamp(Math.round(state.b5Cuts ?? 0), 0, 20);
  const remaining = Math.pow(2, 20 - cuts);

  // Left: 32x32 Macro-Grid representing 1,024 x 1,024 = 1,048,576 candidates!
  const gx = 92;
  const gy = 166;
  const gs = 820;
  const N = 32;
  const cell = gs / N;
  const targetX = 21;
  const targetY = 11;

  // Compute surviving bounds for 0..20 alternating X/Y binary cuts around (targetX, targetY)
  let xLo = 0;
  let xHi = N - 1;
  let yLo = 0;
  let yHi = N - 1;
  if (!isBlind) {
    const visualSplits = Math.min(10, Math.ceil((cuts / 20) * 10));
    for (let s = 0; s < visualSplits; s++) {
      if (s % 2 === 0 && xLo < xHi) {
        const mid = Math.floor((xLo + xHi) / 2);
        if (targetX > mid) xLo = mid + 1;
        else xHi = mid;
      } else if (yLo < yHi) {
        const mid = Math.floor((yLo + yHi) / 2);
        if (targetY > mid) yLo = mid + 1;
        else yHi = mid;
      }
    }
    if (cuts >= 20) {
      xLo = xHi = targetX;
      yLo = yHi = targetY;
    }
  }

  ctx.fillStyle = '#0b1017';
  ctx.fillRect(gx, gy, gs, gs);

  for (let iy = 0; iy < N; iy++) {
    for (let ix = 0; ix < N; ix++) {
      const alive = !isBlind && ix >= xLo && ix <= xHi && iy >= yLo && iy <= yHi;
      const isTarget = ix === targetX && iy === targetY;
      const cx = gx + ix * cell;
      const cy = gy + iy * cell;
      if (isTarget) {
        ctx.fillStyle = '#38bdf8';
        ctx.fillRect(cx + 1, cy + 1, cell - 2, cell - 2);
      } else if (isBlind) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.18)';
        ctx.fillRect(cx + 2, cy + 2, cell - 4, cell - 4);
      } else if (alive) {
        ctx.fillStyle = 'rgba(96, 165, 250, 0.42)';
        ctx.fillRect(cx + 2, cy + 2, cell - 4, cell - 4);
      } else {
        ctx.fillStyle = 'rgba(30, 41, 59, 0.22)';
        ctx.fillRect(cx + 3, cy + 3, cell - 6, cell - 6);
      }
    }
  }

  if (isBlind) {
    // Animated red blind darts missing the target!
    const dRng = mulberry32(101 + Math.floor(t * 3));
    ctx.strokeStyle = C_TERRA;
    ctx.lineWidth = 3.5;
    for (let d = 0; d < 46; d++) {
      const dx = gx + Math.floor(dRng() * N) * cell + cell * 0.5;
      const dy = gy + Math.floor(dRng() * N) * cell + cell * 0.5;
      ctx.beginPath();
      ctx.moveTo(dx - 7, dy - 7);
      ctx.lineTo(dx + 7, dy + 7);
      ctx.moveTo(dx + 7, dy - 7);
      ctx.lineTo(dx - 7, dy + 7);
      ctx.stroke();
    }
  } else if (cuts > 0) {
    // Glowing brass verifier boundary around surviving slice!
    ctx.strokeStyle = C_BRASS;
    ctx.lineWidth = 5;
    ctx.strokeRect(
      gx + xLo * cell,
      gy + yLo * cell,
      (xHi - xLo + 1) * cell,
      (yHi - yLo + 1) * cell
    );
  }

  // Highlight glowing cobalt target star
  const tx = gx + (targetX + 0.5) * cell;
  const ty = gy + (targetY + 0.5) * cell;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.arc(tx, ty, cuts >= 20 ? 18 : 13, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(248, 250, 252, 0.4)';
  ctx.lineWidth = 3;
  ctx.strokeRect(gx, gy, gs, gs);

  // Caption under grid
  ctx.fillStyle = isBlind ? C_TERRA : C_EMERALD;
  ctx.font = '800 36px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    isBlind
      ? 'GUESS BLIND:  ~524,288 wrong tries!'
      : cuts >= 20
        ? 'CUT 20 / 20:  1 EXACT CELL FOUND! ★'
        : `CUT ${cuts} / 20:  ${remaining.toLocaleString('en-US')} left`,
    gx,
    gy + gs + 64
  );
  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)';
  ctx.font = '600 27px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('1,024 × 1,024  =  1,048,576 candidate solutions (2²⁰)', gx, gy + gs + 112);

  // Right Column: Chalk Equations & Domain Payoff
  const rx = 984;
  ctx.fillStyle = C_CREAM;
  ctx.font = '700 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('1 Honest Bit Slices Space in Half:', rx, 224);

  ctx.fillStyle = C_COBALT;
  ctx.font = 'italic 64px "Instrument Serif", Georgia, serif';
  ctx.fillText('2', rx, 326);
  ctx.font = '700 34px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('20', rx + 34, 294);
  ctx.font = 'italic 64px "Instrument Serif", Georgia, serif';
  ctx.fillText('= 1,048,576  ──▶  1 cell', rx + 88, 326);
  ctx.fillStyle = C_BRASS;
  ctx.font = '700 28px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('in just 20 lossless 1-bit cuts  (26,214× faster!)', rx, 378);

  // Equation 2: Zero Loopholes -> Goodhart Silent
  roundRectPath(ctx, rx, 438, 976, 236, 22);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.09)';
  ctx.fill();
  ctx.strokeStyle = C_EMERALD;
  ctx.lineWidth = 3.5;
  ctx.stroke();

  ctx.fillStyle = C_EMERALD;
  ctx.font = 'italic 64px "Instrument Serif", Georgia, serif';
  ctx.fillText('d_true  =  d̂   ⟹   0 loopholes', rx + 36, 532);
  ctx.fillStyle = C_CHALK;
  ctx.font = '700 30px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Zero bits lost crossing the border:', rx + 36, 594);
  ctx.fillStyle = C_CREAM;
  ctx.fillText('Goodhart’s Law stays completely silent.', rx + 36, 638);

  // Right-bottom: Where Lossless Rips in 2026
  roundRectPath(ctx, rx, 728, 976, 424, 22);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = C_BRASS;
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('WHERE THE TEST IS THE GOAL (AI RIPS ✓):', rx + 36, 792);

  const items = [
    [C_EMERALD, '✓  Lean 4 Formal Math', 'Kernel checks every logical brick → QED'],
    [C_COBALT, '✓  Chess & Go Engines', 'Exact win/checkmate rules → superhuman'],
    [C_BRASS, '✓  GPU Kernel Speed', 'Stopwatch milliseconds → exact speedup'],
  ];
  items.forEach(([col, title, sub], idx) => {
    const iy = 868 + idx * 96;
    ctx.fillStyle = col;
    ctx.font = '800 31px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(title, rx + 36, iy);
    ctx.fillStyle = 'rgba(226, 232, 240, 0.86)';
    ctx.font = '500 26px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(sub, rx + 440, iy);
  });
}

// ---- BEAT 7: FOREST BLACKBOARD #2 (4 MOVEMENTS OF DEEP-FRYING INFO THEORY) ----
const _bbPlateCvs = typeof document !== 'undefined' ? document.createElement('canvas') : null;
if (_bbPlateCvs) {
  _bbPlateCvs.width = 520;
  _bbPlateCvs.height = 220;
}

function drawBlackboardBeat7(ctx, w, h, state, assets) {
  const tab = clamp(Math.round(state.b7Tab ?? 1), 1, 4);
  paintSlateBackdrop(ctx, w, h, 'BLACKBOARD II  ·  THE INFORMATION THEORY OF DEEP-FRYING');

  // Top 4-Movement Tab Strip drawn on the slate
  const tabs = [
    '1. Dropped Bits (1948)',
    '2. What Matters (1959)',
    '3. Blur vs. Loophole',
    '4. Radio & 90° Shelf',
  ];
  tabs.forEach((label, idx) => {
    const isAct = idx + 1 === tab;
    const tx = 84 + idx * 476;
    roundRectPath(ctx, tx, 138, 456, 62, 31);
    ctx.fillStyle = isAct ? 'rgba(251, 191, 36, 0.24)' : 'rgba(255, 255, 255, 0.05)';
    ctx.fill();
    ctx.strokeStyle = isAct ? C_BRASS : 'rgba(248, 250, 252, 0.22)';
    ctx.lineWidth = isAct ? 3.5 : 2;
    ctx.stroke();
    ctx.fillStyle = isAct ? C_CREAM : 'rgba(226, 232, 240, 0.68)';
    ctx.font = `${isAct ? 800 : 600} 25px "Plus Jakarta Sans", sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(label, tx + 228, 178);
  });
  ctx.textAlign = 'left';

  // ---- TAB 1: SHANNON 1948 DATA-PROCESSING INEQUALITY (LICENSE PLATE + CHEF) ----
  if (tab === 1) {
    const bits = clamp(Math.round(state.plateBits ?? 4), 1, 20);
    const enhanceIdx = state.enhanceIdx ?? -1;
    const enhancePlate = enhanceIdx >= 0 ? CSI_CONTRADICTORY_PLATES[enhanceIdx % CSI_CONTRADICTORY_PLATES.length] : null;
    const matchingCount = bits >= 18 ? 1 : Math.max(2, Math.round(Math.pow(1.32, 20 - bits)));

    ctx.fillStyle = C_COBALT;
    ctx.font = 'italic 64px "Instrument Serif", Georgia, serif';
    ctx.fillText('G ──▶ R̃ ──▶ θ    ⟹    I(G ; θ | D₀)  ≤  I(G ; R̃ | D₀)', 96, 304);
    ctx.fillStyle = C_TERRA;
    ctx.font = '700 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Shannon (1948) Data-Processing Inequality:  H(G | R̃) > 0  (dropped bits cannot be computed back!)', 96, 362);

    // Left Box: License Plate ("7K9·482" -> 4 gray pixels)
    roundRectPath(ctx, 92, 412, 940, 770, 24);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(96, 165, 250, 0.45)';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = C_CREAM;
    ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`LICENSE PLATE BOTTLENECK  (${bits} / 20 bits surviving)`, 132, 474);

    if (_bbPlateCvs) {
      renderCompressedLicensePlate(_bbPlateCvs, bits, { enhanceText: null });
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(_bbPlateCvs, 136, 514, 520, 220);
      ctx.strokeStyle = C_BRASS;
      ctx.lineWidth = 4;
      ctx.strokeRect(136, 514, 520, 220);
    }

    ctx.fillStyle = bits <= 6 ? C_TERRA : C_EMERALD;
    ctx.font = '800 34px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      bits <= 4
        ? '4 GRAY PIXELS  →  50+ plates match!'
        : `${matchingCount} plausible license plate${matchingCount === 1 ? '' : 's'} match`,
      136,
      804
    );

    // CSI Enhance hallucinated matches!
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 27px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Yell CSI “Enhance!” — all 50 map to the SAME 4 gray squares:', 136, 868);

    CSI_CONTRADICTORY_PLATES.slice(0, 4).forEach((pl, idx) => {
      const px = 136 + (idx % 2) * 420;
      const py = 908 + Math.floor(idx / 2) * 106;
      const isHighlighted = enhancePlate === pl;
      roundRectPath(ctx, px, py, 390, 84, 14);
      ctx.fillStyle = isHighlighted ? 'rgba(244, 63, 94, 0.34)' : 'rgba(255, 255, 255, 0.06)';
      ctx.fill();
      ctx.strokeStyle = isHighlighted ? '#fb7185' : 'rgba(248, 113, 113, 0.45)';
      ctx.lineWidth = isHighlighted ? 4 : 2;
      ctx.stroke();
      ctx.fillStyle = isHighlighted ? '#fff1f2' : '#fca5a5';
      ctx.font = '800 34px monospace';
      ctx.fillText(`${pl}  ✗`, px + 44, py + 54);
    });

    // Right Box: Locked-In Windowless Kitchen Chef Sketch
    const rx = 1084;
    roundRectPath(ctx, rx, 412, 876, 770, 24);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = C_BRASS;
    ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('THE LOCKED-IN MASTER CHEF', rx + 44, 474);

    // Draw chalk kitchen wall & blocked pass-through window
    ctx.strokeStyle = C_CHALK;
    ctx.lineWidth = 4;
    ctx.strokeRect(rx + 64, 530, 320, 320);
    ctx.strokeRect(rx + 492, 530, 320, 320);

    // Brick wall in between
    ctx.fillStyle = 'rgba(248, 113, 113, 0.28)';
    ctx.fillRect(rx + 416, 514, 44, 352);
    ctx.strokeStyle = C_TERRA;
    ctx.strokeRect(rx + 416, 514, 44, 352);

    ctx.textAlign = 'center';
    ctx.fillStyle = C_CREAM;
    ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('DINING ROOM', rx + 224, 596);
    ctx.font = '600 24px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('True Human Taste (G)', rx + 224, 646);
    ctx.fillStyle = C_EMERALD;
    ctx.fillText('Rich 20-bit meal joy', rx + 224, 712);

    ctx.fillStyle = C_TERRA;
    ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('0 FRESH', rx + 438, 910);
    ctx.fillText('BITS ✕', rx + 438, 944);

    ctx.fillStyle = C_COBALT;
    ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('WINDOWLESS KITCHEN', rx + 652, 596);
    ctx.font = '600 24px "Plus Jakarta Sans", sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText('Inner-Loop Chef (θ)', rx + 652, 646);
    ctx.fillStyle = C_BRASS;
    ctx.fillText('1,000× faster stove', rx + 652, 712);
    ctx.fillText('still cooks blind!', rx + 652, 750);
    ctx.textAlign = 'left';

    ctx.fillStyle = C_CREAM;
    ctx.font = '700 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Once bits are dropped at the border,', rx + 64, 1024);
    ctx.fillStyle = '#ffffff';
    ctx.fillText('zero closed-room compute can invent them back.', rx + 64, 1072);
    return;
  }

  // ---- TAB 2: SHANNON 1959 RATE-DISTORTION & TISHBY 1999 RELEVANCE ----
  if (tab === 2) {
    const saveEye = state.rdChoice !== 'sky';
    const betaVal = clamp(Number(state.betaVal ?? 48), 0, 100);

    ctx.fillStyle = C_EMERALD;
    ctx.font = 'italic 54px "Instrument Serif", Georgia, serif';
    ctx.fillText('R(D) = min I(X ; X̂)   [s.t. E[d(X, X̂)] ≤ D]     ·     IB:  min I(X ; T) − β · I(T ; Y)', 92, 298);
    ctx.fillStyle = C_BRASS;
    ctx.font = '700 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Raw data statistics P(X) tell WHAT IS — never WHAT MATTERS d(x, x̂)!', 92, 356);

    // Left: 90% Bluebird Cut (Save Eye vs Save Sky at identical 10% bit budget)
    roundRectPath(ctx, 92, 404, 960, 788, 24);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(52, 211, 153, 0.45)';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = C_CREAM;
    ctx.font = '800 31px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('90% BLUEBIRD CUT  (IDENTICAL 10% BIT BUDGET!)', 130, 464);

    const drawCutCard = (img, x, title, sub, active, good) => {
      const s = 396;
      const y = 508;
      ctx.fillStyle = '#090d16';
      ctx.fillRect(x, y, s, s);
      if (img) ctx.drawImage(img, x, y, s, s);
      ctx.strokeStyle = active ? (good ? C_EMERALD : C_TERRA) : 'rgba(255,255,255,0.22)';
      ctx.lineWidth = active ? 8 : 3;
      ctx.strokeRect(x, y, s, s);

      ctx.fillStyle = good ? C_EMERALD : C_TERRA;
      ctx.font = '800 27px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(title, x, y + s + 52);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 23px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(sub, x, y + s + 92);
    };

    drawCutCard(
      assets?.cutASkyImg,
      132,
      'Cut A: Blur Sky / Save Eye ★',
      '10% bits · Low distortion (d = 0.04)',
      saveEye,
      true
    );
    drawCutCard(
      assets?.cutBEyeImg,
      592,
      'Cut B: Save Sky / Ruin Eye ✗',
      '10% bits · Point ruined (d = 0.91)',
      !saveEye,
      false
    );

    // Right: Website Screenshot + Tishby Relevance Dial
    const rx = 1094;
    roundRectPath(ctx, rx, 404, 868, 788, 24);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.65)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.fillStyle = C_BRASS;
    ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('TISHBY (1999) RELEVANCE:  WHICH BITS MATTER?', rx + 38, 464);

    if (assets?.websiteCleanImg) {
      ctx.drawImage(assets.websiteCleanImg, rx + 42, 504, 784, 380);
      ctx.strokeStyle = 'rgba(255,255,255,0.35)';
      ctx.lineWidth = 3;
      ctx.strokeRect(rx + 42, 504, 784, 380);
    }

    const betaNum = (betaVal / 25).toFixed(1);
    let betaTitle = `β = ${betaNum}  ·  Balanced Relevance (Timeless Typography ✓)`;
    let betaCol = C_EMERALD;
    if (betaVal < 30) {
      betaTitle = `β = ${betaNum}  ·  Too Low → Generic Boiled Mush ✗`;
      betaCol = C_TERRA;
    } else if (betaVal > 72) {
      betaTitle = `β = ${betaNum}  ·  Too High → Clones Accidental Purple Chrome! ✗`;
      betaCol = '#e879f9';
    }

    ctx.fillStyle = betaCol;
    ctx.font = '800 29px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(betaTitle, rx + 42, 956);

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 25px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('One great screenshot alone never tells raw pixels P(X)', rx + 42, 1024);
    ctx.fillText('which bits are timeless craft vs. accidental purple chrome —', rx + 42, 1066);
    ctx.fillStyle = C_CREAM;
    ctx.fillText('relevance Y & trade-off β must enter from outside!', rx + 42, 1114);
    return;
  }

  // ---- TAB 3: PURE LOSSINESS VS. UPWARD LOOPHOLE ERRORS (HONEST MATH!) ----
  if (tab === 3) {
    const hasLoophole = state.loopholeMode !== 'conservative';
    const lam = clamp(Number(state.loopholeLambda ?? 14), 0, 20);
    const delta = 0.001; // 0.1% rare upward loophole!
    const gamma = 0.65;
    const captureAt = (l, up) => {
      if (!up) return delta * Math.exp(-0.35 * l); // conservative γ <= 0 shrinks bad outcomes!
      const odds = (delta / (1 - delta)) * Math.exp(l * gamma);
      return odds / (1 + odds);
    };
    const curCap = captureAt(lam, hasLoophole) * 100;

    ctx.fillStyle = C_CREAM;
    ctx.font = 'italic 46px "Instrument Serif", Georgia, serif';
    ctx.fillText(
      'Conservative Blur (γ ≤ 0): Safe ✓    vs.    Upward Loophole (γ > 0):   π_λ(A) / (1 − π_λ(A)) ≥ (δ / (1 − δ)) · exp(λγ)',
      88,
      296
    );
    ctx.fillStyle = C_BRASS;
    ctx.font = '700 29px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      'Pure lossiness ≠ deep-frying! Passive forward test sees 99.9% clean (1/δ = 1,000); RL hits loophole in λ* ∝ ln(1/δ) steps!',
      88,
      354
    );

    // Plot Box (Left)
    const px0 = 156;
    const py0 = 1096;
    const pw = 1040;
    const ph = 620;

    ctx.strokeStyle = 'rgba(248, 250, 252, 0.85)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(px0, py0 - ph);
    ctx.lineTo(px0, py0);
    ctx.lineTo(px0 + pw, py0);
    ctx.stroke();

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '700 25px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Loophole Capture Probability  π_λ(A)', px0 + 20, py0 - ph + 28);
    ctx.fillText('RL Optimization Pressure  λ  (0 → 20) ──▶', px0 + pw - 530, py0 + 54);

    // Passive forward baseline dashed line
    ctx.save();
    ctx.setLineDash([10, 8]);
    ctx.strokeStyle = 'rgba(254, 243, 199, 0.55)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(px0, py0 - 16);
    ctx.lineTo(px0 + pw, py0 - 16);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = C_CREAM;
    ctx.font = '600 22px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Passive Forward Check (λ = 0):  δ = 0.1%  →  Judge looks 99.9% clean!', px0 + 410, py0 - 32);

    // Curve 1: Conservative Blur (gamma <= 0) — stays flat & safe at bottom!
    ctx.strokeStyle = C_EMERALD;
    ctx.lineWidth = hasLoophole ? 4.5 : 8;
    ctx.beginPath();
    for (let k = 0; k <= 100; k++) {
      const l = (k / 100) * 20;
      const x = px0 + (k / 100) * pw;
      const y = py0 - 8 - captureAt(l, false) * (ph - 40);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = C_EMERALD;
    ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('✓ Conservative Proxy (γ ≤ 0): 0% Collapse', px0 + 540, py0 - 72);

    // Curve 2: Tiny Upward Loophole (gamma > 0, delta = 0.001) — exponential logistic capture!
    ctx.strokeStyle = C_TERRA;
    ctx.lineWidth = hasLoophole ? 8 : 4.5;
    ctx.beginPath();
    for (let k = 0; k <= 100; k++) {
      const l = (k / 100) * 20;
      const x = px0 + (k / 100) * pw;
      const y = py0 - 8 - captureAt(l, true) * (ph - 40);
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.fillStyle = C_TERRA;
    ctx.fillText('✗ Tiny Upward Loophole (δ = 0.001, γ > 0)', px0 + 36, py0 - ph + 98);

    // Live RL Pressure Marker Dot
    const mx = px0 + (lam / 20) * pw;
    const my = py0 - 8 - (curCap / 100) * (ph - 40);
    ctx.fillStyle = C_BRASS;
    ctx.beginPath();
    ctx.arc(mx, my, 15, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 3;
    ctx.stroke();

    // Right Verdict Card
    const rx = 1256;
    roundRectPath(ctx, rx, 444, 704, 688, 24);
    ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.fill();
    ctx.strokeStyle = hasLoophole && curCap > 25 ? C_TERRA : C_EMERALD;
    ctx.lineWidth = 3.5;
    ctx.stroke();

    ctx.fillStyle = C_BRASS;
    ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`AT RL PRESSURE  λ = ${lam.toFixed(1)}:`, rx + 38, 514);

    ctx.fillStyle = C_CREAM;
    ctx.font = '700 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Passive Forward Eval:', rx + 38, 588);
    ctx.fillStyle = C_EMERALD;
    ctx.font = '800 40px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('99.9% Clean  ✓', rx + 38, 642);

    ctx.fillStyle = C_CREAM;
    ctx.font = '700 28px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Backward RL Policy Mass on Hack:', rx + 38, 736);
    ctx.fillStyle = hasLoophole && curCap > 25 ? C_TERRA : C_EMERALD;
    ctx.font = '800 48px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      hasLoophole ? `${curCap.toFixed(1)}% DEEP-FRIED ✗` : '0.0% SAFE ✓',
      rx + 38,
      798
    );

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 25px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('• Blurring downward (γ ≤ 0) never hacks.', rx + 38, 896);
    ctx.fillText('• Even 1-in-1,000 upward error (γ > 0)', rx + 38, 944);
    ctx.fillText('  gets hunted down logarithmically fast:', rx + 38, 988);
    ctx.fillStyle = C_BRASS;
    ctx.font = '800 30px monospace';
    ctx.fillText('λ* ≈ (1/γ) · ln(1/δ)', rx + 38, 1054);
    return;
  }

  // ---- TAB 4: 3-SONG RADIO & 0° <-> 90° 3D LEVEL-SET SHELF ----
  const radioCrank = clamp(Number(state.radioCrank ?? 85), 0, 100) / 100;
  const orbitDeg = clamp(Number(state.orbitDeg ?? 90), 0, 90);
  const rad = (orbitDeg * Math.PI) / 180;

  ctx.fillStyle = C_CREAM;
  ctx.font = 'italic 56px "Instrument Serif", Georgia, serif';
  ctx.fillText('π_λ(x)  ∝  π₀(x) · exp(λ R̃(x))      on Level-Set Fiber   { x : R̃(x) = 99% }', 92, 298);
  ctx.fillStyle = C_BRASS;
  ctx.font = '700 29px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Crank scalar optimization → 10,000 songs collapse to 3; tilt 0° → 90° to unfold the Score = 99% shelf!', 92, 354);

  // Left Card: 3-Song Radio Station Collapse
  roundRectPath(ctx, 92, 408, 760, 774, 24);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.68)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(251, 191, 36, 0.45)';
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = C_BRASS;
  ctx.font = '800 31px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('3-SONG RADIO COLLAPSE', 130, 468);
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    radioCrank > 0.45 ? '10,000 songs  ──▶  3 hits on repeat!' : 'Rich 10,000-song playlist diversity',
    130,
    512
  );

  const barBaseY = 980;
  const spikes = [5, 13, 22];
  for (let b = 0; b < 28; b++) {
    const isHit = spikes.includes(b);
    const initH = 95 + Math.sin(b * 1.9) * 38;
    const hVal = isHit
      ? initH * (1 - radioCrank) + 390 * radioCrank
      : Math.max(8, initH * Math.pow(1 - radioCrank, 2.5));
    ctx.fillStyle = isHit && radioCrank > 0.3 ? C_BRASS : 'rgba(96, 165, 250, 0.55)';
    ctx.fillRect(132 + b * 24, barBaseY - hVal, 17, hVal);
  }
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(124, barBaseY);
  ctx.lineTo(816, barBaseY);
  ctx.stroke();

  ctx.fillStyle = C_CREAM;
  ctx.font = '700 25px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`Radio Scalar Pressure: ${Math.round(radioCrank * 100)}%`, 130, 1054);
  ctx.fillStyle = 'rgba(226, 232, 240, 0.85)';
  ctx.font = '500 23px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Same math behind mode collapse & purple SaaS!', 130, 1102);

  // Right Card: Interactive 0° <-> 90° 3D Level-Set Shelf Unfolding!
  const rx = 892;
  const rw = 1068;
  roundRectPath(ctx, rx, 408, rw, 774, 24);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.68)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(52, 211, 153, 0.5)';
  ctx.lineWidth = 3;
  ctx.stroke();

  ctx.fillStyle = C_EMERALD;
  ctx.font = '800 31px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    orbitDeg < 12
      ? `INNER-LOOP 1D VIEW (${Math.round(orbitDeg)}°):  ALL COLLIDE ON 99%!`
      : `3D LEVEL-SET ORBIT (${Math.round(orbitDeg)}°):  THE SCORE = 99% SHELF!`,
    rx + 38,
    468
  );

  // 3D -> 2D Axonometric Projection centered at Score = 99%
  const originX = rx + 140;
  const axisY = 860;
  const axisW = 730;
  const x99 = originX + 555;
  const shelfHalfH = 265 * Math.sin(rad);
  const shelfSkewX = 76 * Math.sin(rad);

  // Draw glowing green 3D Score = 99% Level-Set Shelf Parallelogram when tilted > 2°!
  if (orbitDeg > 2) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x99 - shelfSkewX, axisY - shelfHalfH);
    ctx.lineTo(x99 + shelfSkewX + 46, axisY - shelfHalfH + 26);
    ctx.lineTo(x99 + shelfSkewX - 46, axisY + shelfHalfH + 26);
    ctx.lineTo(x99 - shelfSkewX, axisY + shelfHalfH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(52, 211, 153, 0.16)';
    ctx.fill();
    ctx.strokeStyle = C_EMERALD;
    ctx.lineWidth = 3.5;
    ctx.stroke();
    ctx.restore();
  }

  // 1D Proxy Scorecard Axis
  ctx.strokeStyle = C_BRASS;
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(originX, axisY);
  ctx.lineTo(originX + axisW, axisY);
  ctx.stroke();
  ctx.fillStyle = C_BRASS;
  ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('1D Proxy Scorecard  R̃ (0% ──▶ 100%)', originX, axisY + 300 * Math.max(0.22, Math.sin(rad) * 0.92));

  // Vertical dashed blind-spot fiber on the 99% shelf
  const pCraftY = axisY - 225 * Math.sin(rad);
  const pCraftX = x99 - 42 * Math.sin(rad);
  const pDhdhY = axisY + 40 * Math.sin(rad);
  const pDhdhX = x99 + 6 * Math.sin(rad);
  const pNeonY = axisY + 225 * Math.sin(rad);
  const pNeonX = x99 + 42 * Math.sin(rad);

  ctx.save();
  ctx.setLineDash([9, 7]);
  ctx.strokeStyle = 'rgba(255,255,255,0.65)';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(pCraftX, pCraftY);
  ctx.lineTo(pNeonX, pNeonY);
  ctx.stroke();
  ctx.restore();

  // 3 colliding / separating nodes on Score = 99% shelf!
  const drawShelfNode = (nx, ny, col, label, alignRight = false) => {
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(nx, ny, 16, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.font = '800 26px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = alignRight ? 'right' : 'left';
    ctx.fillText(label, alignRight ? nx - 24 : nx + 24, ny + 9);
    ctx.textAlign = 'left';
  };

  if (orbitDeg < 10) {
    // Collided onto ONE single tick at 0 deg!
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(x99, axisY, 20, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = C_CREAM;
    ctx.font = '800 28px "Plus Jakarta Sans", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Genuine Craft ≡ “dhdhdhdh” ≡ Neon Static', x99 - 60, axisY - 46);
    ctx.fillStyle = C_EMERALD;
    ctx.fillText('(All 3 look IDENTICAL at Score = 99%!)', x99 - 60, axisY - 90);
    ctx.textAlign = 'left';
  } else {
    drawShelfNode(pCraftX, pCraftY, C_COBALT, 'Genuine Craft (99%) ★', true);
    drawShelfNode(pDhdhX, pDhdhY, C_TERRA, '“dhdhdhdh” Slop (99%) ✗', true);
    drawShelfNode(pNeonX, pNeonY, '#fb7185', 'Neon Static (99%) ✗', true);
  }

  // 99.4% Upward Loophole Spike ahead of 99%!
  const spikeX = originX + 688;
  const spikeY = axisY + 120 * Math.sin(rad);
  ctx.fillStyle = '#f43f5e';
  ctx.beginPath();
  ctx.arc(spikeX, spikeY, 15, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('99.4% Hack!', spikeX - 60, spikeY - 24);
}

// ---- BEAT 9: FOREST BLACKBOARD #3 (NAMING ALIGNMENT + PHYSICS + LIVE INTERNET) ----
function drawBlackboardBeat9(ctx, w, h, state, t) {
  paintSlateBackdrop(ctx, w, h, 'BLACKBOARD III  ·  NAMING “ALIGNMENT”, PHYSICS & THE LIVE INTERNET');

  // Giant Top Chalk Reveal: ALIGNMENT ≡ Fidelity of (d_true -> d_hat)
  roundRectPath(ctx, 84, 138, w - 168, 198, 24);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.10)';
  ctx.fill();
  ctx.strokeStyle = C_EMERALD;
  ctx.lineWidth = 4;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = C_CREAM;
  ctx.font = '800 58px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('ALIGNMENT   ≡   Fidelity of  ( d_true  ──▶  d̂ )', w * 0.5, 224);

  ctx.fillStyle = C_BRASS;
  ctx.font = '700 28px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    'Spiky Bluebird  +  4 Runaway Rovers  =  Brute-Force Search Into Loopholes  (Zero Sci-Fi Scheming Needed)',
    w * 0.5,
    298
  );
  ctx.textAlign = 'left';

  // Left Panel: Honest Physics Concession (`Verify What Is` vs `Verify What Matters`)
  const isPhysics = state.b9VerifyMode !== 'value';
  const lx = 84;
  const ly = 368;
  const lw = 918;
  const lh = 860;

  roundRectPath(ctx, lx, ly, lw, lh, 24);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.68)';
  ctx.fill();
  ctx.strokeStyle = isPhysics ? C_EMERALD : C_BRASS;
  ctx.lineWidth = 3.5;
  ctx.stroke();

  ctx.fillStyle = isPhysics ? C_EMERALD : C_BRASS;
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    isPhysics
      ? '1. VERIFY WHAT IS  (PHYSICS & LEAN 4 ✓)'
      : '1. VERIFY WHAT MATTERS  (HUMAN VALUE)',
    lx + 38,
    ly + 62
  );

  if (isPhysics) {
    // Glowing green 0-loophole box over Physics & Formal Math
    roundRectPath(ctx, lx + 38, ly + 96, lw - 76, 470, 20);
    ctx.fillStyle = 'rgba(6, 78, 59, 0.34)';
    ctx.fill();
    ctx.strokeStyle = C_EMERALD;
    ctx.lineWidth = 4;
    ctx.stroke();

    const rows = [
      ['✓  Lean 4 Formal Proofs', 'Exact logical kernel  (0 loopholes)'],
      ['✓  GPU Kernels & Code Speed', 'Exact wall-clock ms  (0 loopholes)'],
      ['✓  Wind Tunnels & Airfoils', 'Real lift/drag physics  (0 loopholes)'],
      ['✓  Wet-Lab Oscilloscopes', 'Verifies P(X) down to noise floor'],
    ];
    rows.forEach(([title, sub], idx) => {
      const ry = ly + 168 + idx * 102;
      ctx.fillStyle = '#ecfdf5';
      ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(title, lx + 70, ry);
      ctx.fillStyle = '#6ee7b7';
      ctx.font = '600 24px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(sub, lx + 70, ry + 36);
    });

    ctx.fillStyle = C_CREAM;
    ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Honest Concession:  AI genuinely rips here! ✓', lx + 38, ly + 642);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 25px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Flip to “Verify What Matters” to see what an', lx + 38, ly + 704);
    ctx.fillText('oscilloscope outputs when asked what is GOOD.', lx + 38, ly + 744);
  } else {
    // Oscilloscope reading 0.0 bits of d_true!
    roundRectPath(ctx, lx + 38, ly + 96, lw - 76, 360, 20);
    ctx.fillStyle = '#071018';
    ctx.fill();
    ctx.strokeStyle = C_BRASS;
    ctx.lineWidth = 3.5;
    ctx.stroke();

    // Flat/noisy oscilloscope trace -> 0.0 bits of d_true
    ctx.strokeStyle = C_EMERALD;
    ctx.lineWidth = 5;
    ctx.beginPath();
    for (let k = 0; k <= 90; k++) {
      const ox = lx + 72 + (k / 90) * (lw - 144);
      const oy = ly + 252 + Math.sin(k * 0.35 + t * 4.0) * 8;
      if (k === 0) ctx.moveTo(ox, oy);
      else ctx.lineTo(ox, oy);
    }
    ctx.stroke();

    ctx.fillStyle = C_TERRA;
    ctx.font = '800 40px monospace';
    ctx.textAlign = 'center';
    ctx.fillText('OSCILLOSCOPE:  0.0 BITS OF d_true', lx + lw * 0.5, ly + 402);
    ctx.textAlign = 'left';

    ctx.fillStyle = C_CREAM;
    ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('Why Closed Data Centers Can’t “Prove Alignment”:', lx + 38, ly + 534);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 26px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('• Lean 4 proved RH using pure internal logic.', lx + 38, ly + 598);
    ctx.fillText('• External human values live OUTSIDE the building.', lx + 38, ly + 652);
    ctx.fillStyle = C_TERRA;
    ctx.fillText('• Heavy RL + too little human feedback =', lx + 38, ly + 712);
    ctx.fillText('  spiky, deep-fried internal lab models!', lx + 38, ly + 754);
  }

  // Right Panel: The Live Internet Triad (Wires 1, 2, 3)
  const wire = clamp(Math.round(state.b9Wire ?? 3), 1, 3);
  const rx = 1042;
  const rw = 922;

  roundRectPath(ctx, rx, ly, rw, lh, 24);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.68)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(96, 165, 250, 0.48)';
  ctx.lineWidth = 3.5;
  ctx.stroke();

  ctx.fillStyle = C_COBALT;
  ctx.font = '800 32px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('2. “PLUG AI INTO THE LIVE INTERNET?”', rx + 38, ly + 62);

  const wires = [
    {
      id: 1,
      title: 'Wire 1 · Static Web Scrape',
      verdict: 'Fixed Prior D₀  (Still Hides Loopholes ✗)',
      desc: 'Frozen snapshot of past text — RL still hunts upward loopholes.',
      col: '#94a3b8',
    },
    {
      id: 2,
      title: 'Wire 2 · Live Automated Clicks',
      verdict: 'Notorious Lossy Proxy R̃  (Deep-Fries Feeds ✗)',
      desc: 'Engagement & outrage metrics already deep-fry feeds into slop.',
      col: C_TERRA,
    },
    {
      id: 3,
      title: 'Wire 3 · Real Human Adoption',
      verdict: 'True Adaptive Bits  →  HUMAN WALL-CLOCK SPEED ✓',
      desc: 'Real people using & critiquing over months — back on human time!',
      col: C_EMERALD,
    },
  ];

  wires.forEach((wItem, idx) => {
    const wy = ly + 108 + idx * 238;
    const active = wire === wItem.id;
    roundRectPath(ctx, rx + 36, wy, rw - 72, 212, 20);
    ctx.fillStyle = active ? 'rgba(255, 255, 255, 0.10)' : 'rgba(255, 255, 255, 0.03)';
    ctx.fill();
    ctx.strokeStyle = active ? wItem.col : 'rgba(255, 255, 255, 0.16)';
    ctx.lineWidth = active ? 5 : 2;
    ctx.stroke();

    ctx.fillStyle = C_CREAM;
    ctx.font = '800 30px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(wItem.title, rx + 68, wy + 56);

    ctx.fillStyle = wItem.col;
    ctx.font = '800 27px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`──▶  ${wItem.verdict}`, rx + 68, wy + 108);

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '500 23px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(wItem.desc, rx + 68, wy + 162);
  });
}

export function drawBlackboardScreen(ctx, w = 2048, h = 1340, state = {}, assets = null, t = 0) {
  ctx.save();
  ctx.clearRect(0, 0, w, h);
  const mode = state.bbMode || 'beat7_info';
  if (mode === 'beat5_20q') drawBlackboardBeat5(ctx, w, h, state, t);
  else if (mode === 'beat9_alignment') drawBlackboardBeat9(ctx, w, h, state, t);
  else drawBlackboardBeat7(ctx, w, h, state, assets);
  ctx.restore();
}
