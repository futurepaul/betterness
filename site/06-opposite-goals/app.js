import { initExhibitShell } from '../src/shared/shell.js';

initExhibitShell();

/**
 * Exact 110-word realistic lease-renewal email mixing genuine human warmth
 * with critical buried legal traps.
 * Each entry: [word, lawyerPriority (higher = kept longer), friendPriority (higher = kept longer)]
 */
const WORD_DATA = [
  // Greeting & warm appreciation (19 words)
  ['Hey', 12, 68],
  ['Maya,', 28, 76],
  ["we've", 10, 95],
  ['truly', 8, 62],
  ['loved', 9, 99],
  ['having', 11, 94],
  ['you', 14, 93],
  ['in', 15, 91],
  ['4B,', 36, 92],
  ['and', 6, 40],
  ["you've", 7, 64],
  ['been', 5, 55],
  ['our', 8, 70],
  ['favorite', 6, 90],
  ['neighbor', 10, 89],
  ['this', 4, 38],
  ['whole', 4, 46],
  ['past', 5, 36],
  ['year!', 5, 60],

  // Hallway repaint & coffee invite (27 words)
  ["I'm", 9, 72],
  ['happy', 11, 96],
  ['to', 13, 58],
  ['repaint', 32, 97],
  ['the', 7, 45],
  ['upstairs', 18, 56],
  ['hallway', 31, 98],
  ['next', 29, 88],
  ['month', 30, 87],
  ['in', 5, 34],
  ['that', 4, 35],
  ['warm', 6, 66],
  ['cream', 8, 59],
  ['shade', 7, 54],
  ['you', 6, 52],
  ['liked,', 7, 65],
  ['and', 5, 39],
  ["let's", 8, 86],
  ['definitely', 6, 63],
  ['grab', 9, 85],
  ['coffee', 10, 100],
  ['on', 6, 48],
  ['Saturday', 12, 84],
  ['morning', 8, 61],
  ['to', 5, 37],
  ['catch', 7, 74],
  ['up.', 7, 73],

  // Buried legal traps (47 words)
  ['Standard', 22, 18],
  ['paperwork', 26, 20],
  ['note', 24, 19],
  ['attached:', 34, 17],
  ['your', 40, 22],
  ['lease', 99, 25],
  ['auto-renews', 100, 16],
  ['for', 58, 14],
  ['24', 98, 15],
  ['months', 97, 15],
  ['at', 44, 12],
  ['an', 35, 11],
  ['8%', 82, 13],
  ['increase', 78, 13],
  ['unless', 96, 10],
  ['written', 94, 9],
  ['certified', 95, 8],
  ['notice', 93, 9],
  ['arrives', 89, 8],
  ['90', 92, 7],
  ['days', 91, 7],
  ['prior;', 90, 6],
  ['late', 74, 6],
  ['move-out', 75, 10],
  ['incurs', 66, 5],
  ['a', 38, 5],
  ['$450/day', 98.5, 4],
  ['holdover', 88, 4],
  ['fee,', 87, 4],
  ['and', 42, 11],
  ['upon', 52, 6],
  ['renewal', 72, 21],
  ['tenant', 86, 5],
  ['waives', 95.5, 3],
  ['all', 62, 8],
  ['sublet', 89.5, 3],
  ['rights', 85, 3],
  ['and', 41, 9],
  ['assumes', 80, 4],
  ['full', 68, 7],
  ['HVAC', 87.5, 2],
  ['repair', 79, 2],
  ['costs', 70, 2],
  ['above', 84, 1],
  ['$200.', 86.5, 1],

  // Warm sign-off (19 words) -> 19 + 27 + 45 + 19 = 110 EXACT WORDS!
  ['Truly', 8, 57],
  ['grateful', 11, 83],
  ["you're", 10, 79],
  ['staying', 33, 82],
  ['right', 6, 49],
  ['here', 8, 53],
  ['with', 6, 50],
  ['us', 5, 47],
  ['this', 4, 43],
  ['spring—hope', 7, 71],
  ['your', 5, 44],
  ['week', 6, 51],
  ['feels', 5, 67],
  ['calm,', 6, 77],
  ['bright,', 5, 69],
  ['and', 4, 41],
  ['sunny!', 6, 81],
  ['—Warmly,', 15, 80],
  ['Dan', 16, 78],
];

const TOTAL_WORDS = WORD_DATA.length; // 110 exact words

// Compute strict 1..110 rank order for Lawyer and Friend (1 = highest priority, kept all the way to 1 word)
function computeRanks(scoreIndex) {
  const order = WORD_DATA.map((item, idx) => ({ idx, score: item[scoreIndex] }));
  order.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const ranks = new Int32Array(TOTAL_WORDS);
  order.forEach((entry, pos) => {
    ranks[entry.idx] = pos + 1;
  });
  return ranks;
}

const lawyerRanks = computeRanks(1);
const friendRanks = computeRanks(2);

const lawyerTextEl = document.getElementById('lawyer-text');
const friendTextEl = document.getElementById('friend-text');
const lawyerCountEl = document.getElementById('lawyer-count');
const friendCountEl = document.getElementById('friend-count');
const readoutEl = document.getElementById('readout-line');
const budgetSlider = document.getElementById('budget-slider');

// Build DOM word spans once for smooth CSS opacity/highlight transitions
const lawyerSpans = [];
const friendSpans = [];

function populateParagraph(container, targetArr) {
  const frag = document.createDocumentFragment();
  WORD_DATA.forEach(([word], idx) => {
    const span = document.createElement('span');
    span.className = 'word-tok is-kept';
    span.textContent = word;
    targetArr.push(span);
    frag.appendChild(span);
    if (idx < TOTAL_WORDS - 1) {
      frag.appendChild(document.createTextNode(' '));
    }
  });
  container.appendChild(frag);
}

populateParagraph(lawyerTextEl, lawyerSpans);
populateParagraph(friendTextEl, friendSpans);

function updateCompression() {
  // Slider value 0..80 maps left-to-right from 100% words kept -> 20% words kept
  const compressedPct = Number(budgetSlider.value); // 0..80
  const keepPct = 100 - compressedPct; // 100..20
  const keepCount = Math.max(1, Math.round((TOTAL_WORDS * keepPct) / 100));
  const showAmberSalience = keepPct <= 85;

  let sharedKept = 0;

  for (let i = 0; i < TOTAL_WORDS; i++) {
    const lKept = lawyerRanks[i] <= keepCount;
    const fKept = friendRanks[i] <= keepCount;
    if (lKept && fKept) sharedKept++;

    const lSpan = lawyerSpans[i];
    if (!lKept) {
      lSpan.className = 'word-tok is-dropped';
    } else if (showAmberSalience && lawyerRanks[i] <= Math.min(keepCount, 26)) {
      lSpan.className = 'word-tok is-salient';
    } else {
      lSpan.className = 'word-tok is-kept';
    }

    const fSpan = friendSpans[i];
    if (!fKept) {
      fSpan.className = 'word-tok is-dropped';
    } else if (showAmberSalience && friendRanks[i] <= Math.min(keepCount, 26)) {
      fSpan.className = 'word-tok is-salient';
    } else {
      fSpan.className = 'word-tok is-kept';
    }
  }

  lawyerCountEl.textContent = `${keepCount} words kept`;
  friendCountEl.textContent = `${keepCount} words kept`;

  if (keepPct === 100) {
    readoutEl.innerHTML = `Budget: <strong>100% words kept</strong> (${TOTAL_WORDS} / ${TOTAL_WORDS}) &nbsp;·&nbsp; Raw input before compression`;
  } else {
    readoutEl.innerHTML = `Budget: <strong>${keepPct}% words kept</strong> (${keepCount} / ${TOTAL_WORDS}) &nbsp;·&nbsp; Overlap between summaries: <span class="accent-text">${sharedKept} shared words</span>`;
  }
}

budgetSlider.addEventListener('input', updateCompression);

updateCompression();
