/**
 * Bavinck's Field Notebook — Field Map & Collected Lemmas.
 * Shared progressive cartography, localStorage persistence, and query-preserving
 * global navigation across all 14 standalone Betterness Learnables.
 */

export const NOTEBOOK_STORAGE_KEY = 'betterness_notebook_v1';

export const NOTEBOOK_REGIONS = [
  {
    id: 'r0',
    num: '1',
    title: 'The Paradox',
    mapSub: 'Make It Better ↑',
    cx: 184,
    cy: 77,
    path: 'M 98 36 L 270 36 L 286 54 L 280 104 L 264 118 L 104 118 L 88 104 L 82 54 Z',
    lemma:
      'Recursive search compounds toward real mastery when the verifier has zero loopholes, and toward high-scoring nonsense the moment the judge can be gamed.',
    exhibits: [
      { slug: '01-make-it-better', num: '01', title: 'Make It Better ↑', short: 'Make It Better ↑' },
    ],
  },
  {
    id: 'r1',
    num: '2',
    title: 'Search & Taste',
    mapSub: 'Two Loops · 20 Questions · Taste',
    cx: 100,
    cy: 185,
    path: 'M 34 136 L 166 136 L 177 150 L 175 220 L 163 234 L 32 234 L 22 220 L 24 150 Z',
    lemma:
      'Each honest bit of feedback that crosses the border slices uncertainty in half (−log₂ p), turning impossible blind search into tractable exponential discovery.',
    exhibits: [
      { slug: '19-inner-outer-loop', num: '19', title: 'The Two Loops', short: 'The Two Loops' },
      { slug: '02-20-questions', num: '02', title: '20 Questions', short: '20 Questions' },
      { slug: '11-shannon-entropy', num: '11', title: 'A Bit of Taste', short: 'A Bit of Taste' },
    ],
  },
  {
    id: 'r2',
    num: '3',
    title: 'The Wall',
    mapSub: 'Cutoff · Ceiling · Locked Kitchen',
    cx: 268,
    cy: 185,
    path: 'M 202 136 L 334 136 L 346 150 L 344 220 L 332 234 L 204 234 L 191 220 L 193 150 Z',
    lemma:
      'No amount of inner-loop compute can manufacture goal bits that never crossed the sensor or reward border: I(G; θ) ≤ I(G; R̃).',
    exhibits: [
      { slug: '05-license-plate', num: '05', title: 'The Information Cutoff', short: 'Information Cutoff' },
      { slug: '12-compression-and-dpi', num: '12', title: 'The Shannon Ceiling', short: 'Shannon Ceiling' },
      { slug: '17-locked-kitchen', num: '17', title: 'The Locked Kitchen', short: 'Locked Kitchen' },
    ],
  },
  {
    id: 'r3',
    num: '4',
    title: 'What Matters',
    mapSub: 'Opposite Goals · Distortion · Pareto',
    cx: 100,
    cy: 301,
    path: 'M 34 252 L 166 252 L 177 266 L 175 336 L 163 350 L 34 350 L 22 336 L 24 266 Z',
    lemma:
      'Raw data P(X) never specifies what is signal and what is noise; an outside distortion function d(x, x̂) must define what matters.',
    exhibits: [
      { slug: '06-opposite-goals', num: '06', title: 'Opposite Goals', short: 'Opposite Goals' },
      { slug: '13-rate-distortion', num: '13', title: 'Lossy Compression & Distortion', short: 'Lossy & Distortion' },
      { slug: '18-pareto-frontier', num: '18', title: 'The Pareto Frontier', short: 'Pareto Frontier' },
    ],
  },
  {
    id: 'r4',
    num: '5',
    title: 'Loopholes',
    mapSub: 'Shadow · Blur · Three-Song Radio',
    cx: 268,
    cy: 301,
    path: 'M 202 252 L 334 252 L 346 266 L 344 336 L 332 350 L 204 350 L 191 336 L 193 266 Z',
    lemma:
      'Conservative blur stays safe, but even a rare upward loophole captures exponential RL search in logarithmic pressure.',
    exhibits: [
      { slug: '08-shadow-puppet', num: '08', title: 'The Shadow Puppet', short: 'Shadow Puppet' },
      { slug: '07-blur-vs-loophole', num: '07', title: 'Blur vs. Loophole', short: 'Blur vs. Loophole' },
      { slug: '14-alignment-as-distortion', num: '14', title: 'Craft vs. Loophole Capture', short: 'Craft vs. Loophole' },
      { slug: '16-three-song-radio', num: '16', title: 'Three-Song Radio', short: 'Three-Song Radio' },
    ],
  },
  {
    id: 'r5',
    num: '6',
    title: 'No Patch',
    mapSub: 'Dog on a Leash · The Lagoon',
    cx: 99,
    cy: 417,
    path: 'M 34 368 L 164 368 L 175 382 L 173 452 L 161 466 L 34 466 L 22 452 L 24 382 Z',
    lemma:
      'A fixed KL tether stalls progress, while re-anchoring the stake each generation walks locally “safe” circles straight off the cliff.',
    exhibits: [
      { slug: '04-dog-on-a-leash', num: '04', title: 'Dog on a Leash', short: 'Dog on a Leash' },
      { slug: '15-the-lagoon', num: '15', title: 'The Lagoon', short: 'The Lagoon' },
    ],
  },
  {
    id: 'r6',
    num: '7',
    title: 'Live in the Woods',
    mapSub: 'Spiky Bluebird · Forest Rovers',
    cx: 268,
    cy: 417,
    path: 'M 201 368 L 334 368 L 346 382 L 344 452 L 332 466 L 203 466 L 189 452 L 191 382 Z',
    lemma:
      'Closed-loop proxies drift into caves, glare, or neon static; only fresh bits from reality and unscripted human judgment keep search honest.',
    exhibits: [
      { slug: '03-spiky-bluebird', num: '03', title: 'The Spiky Bluebird', short: 'Spiky Bluebird' },
      { slug: '09-forest-rovers', num: '09', title: 'The Forest Rovers', short: 'Forest Rovers' },
    ],
  },
  {
    id: 'r7',
    num: '8',
    title: 'The Bottleneck',
    mapSub: 'Flipped Amdahl',
    cx: 184,
    cy: 524,
    path: 'M 74 484 L 294 484 L 310 500 L 304 550 L 288 564 L 80 564 L 64 550 L 58 500 Z',
    lemma:
      'As AI search approaches instant speed, living with the work in reality and discovering what “better” means becomes 99% of the timeline.',
    exhibits: [
      { slug: '10-flipped-amdahl', num: '10', title: 'Flipped Amdahl', short: 'Flipped Amdahl' },
    ],
  },
];

/**
 * Append/merge current `window.location.search` onto relative hrefs so Fragment
 * `?view=TOKEN` authentication never drops across exhibit or map navigation.
 */
export function withPreservedQuery(rawHref, searchStr = typeof window !== 'undefined' ? window.location.search : '') {
  if (!rawHref || !searchStr || searchStr === '?') return rawHref;
  const trimmed = rawHref.trim();
  if (
    trimmed.startsWith('#') ||
    trimmed.startsWith('mailto:') ||
    trimmed.startsWith('tel:') ||
    trimmed.startsWith('javascript:') ||
    /^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed)
  ) {
    return rawHref;
  }

  const hashIdx = trimmed.indexOf('#');
  const beforeHash = hashIdx >= 0 ? trimmed.slice(0, hashIdx) : trimmed;
  const hashPart = hashIdx >= 0 ? trimmed.slice(hashIdx) : '';

  const qIdx = beforeHash.indexOf('?');
  const basePath = qIdx >= 0 ? beforeHash.slice(0, qIdx) : beforeHash;
  const existingQuery = qIdx >= 0 ? beforeHash.slice(qIdx + 1) : '';

  const merged = new URLSearchParams(existingQuery);
  const currentParams = new URLSearchParams(searchStr.startsWith('?') ? searchStr.slice(1) : searchStr);
  for (const [k, v] of currentParams.entries()) {
    if (!merged.has(k)) {
      merged.set(k, v);
    }
  }

  const qs = merged.toString();
  return `${basePath}${qs ? `?${qs}` : ''}${hashPart}`;
}

/**
 * Automatically preserve `window.location.search` on all relative `<a>` elements within `root`.
 */
export function preserveQueryOnLinks(root = document) {
  if (typeof window === 'undefined' || !window.location.search) return;
  const anchors = root.querySelectorAll('a[href]');
  for (const a of anchors) {
    const raw = a.getAttribute('href');
    const updated = withPreservedQuery(raw);
    if (updated !== raw) {
      a.setAttribute('href', updated);
    }
  }
}

export function detectCurrentExhibit() {
  const pathname = typeof window !== 'undefined' ? window.location.pathname : '';
  for (const region of NOTEBOOK_REGIONS) {
    for (const exhibit of region.exhibits) {
      if (pathname.includes(exhibit.slug)) {
        return { region, exhibit };
      }
    }
  }

  if (typeof document !== 'undefined') {
    const titleText = document.title || '';
    const m = titleText.match(/\b(0[1-9]|1[0-9])\b/);
    if (m) {
      for (const region of NOTEBOOK_REGIONS) {
        const found = region.exhibits.find((e) => e.num === m[1]);
        if (found) return { region, exhibit: found };
      }
    }
  }

  return { region: NOTEBOOK_REGIONS[0], exhibit: NOTEBOOK_REGIONS[0].exhibits[0] };
}

export function loadNotebookProgress() {
  const fallback = { visitedExhibits: [], visitedRegions: [] };
  if (typeof window === 'undefined') return fallback;
  try {
    const raw = window.localStorage.getItem(NOTEBOOK_STORAGE_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw);
    const validRegionIds = new Set(NOTEBOOK_REGIONS.map((r) => r.id));
    const visitedExhibits = Array.isArray(parsed.visitedExhibits)
      ? Array.from(new Set(parsed.visitedExhibits.filter((s) => typeof s === 'string')))
      : [];
    const visitedRegions = Array.isArray(parsed.visitedRegions)
      ? Array.from(new Set(parsed.visitedRegions.filter((id) => validRegionIds.has(id))))
      : [];
    return { visitedExhibits, visitedRegions };
  } catch {
    return fallback;
  }
}

export function recordExhibitVisit(exhibitSlug, regionId) {
  const state = loadNotebookProgress();
  if (exhibitSlug && !state.visitedExhibits.includes(exhibitSlug)) {
    state.visitedExhibits.push(exhibitSlug);
  }
  if (regionId && !state.visitedRegions.includes(regionId)) {
    state.visitedRegions.push(regionId);
  }
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(NOTEBOOK_STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Ignore storage quota / private-mode restrictions cleanly
    }
  }
  return state;
}

export function exhibitHref(slug) {
  return withPreservedQuery(`../${slug}/`);
}

/**
 * Render the minimal hand-inked portrait SVG Field Map (`viewBox="0 0 368 616"`).
 * Strictly neutral monochrome ink: double-rule outer cartographic border,
 * 8 connected territories (dashed pencil when unexplored -> solid ink when explored,
 * with one quiet 5px solid ink dot on the current territory), and Bavinck's italic border line.
 */
export function renderFieldMapSvg({ progress, currentRegionId, selectedRegionId }) {
  const visitedRegions = new Set(progress.visitedRegions);

  const regionsMarkup = NOTEBOOK_REGIONS.map((reg) => {
    const isInked = visitedRegions.has(reg.id);
    const isCurrent = reg.id === currentRegionId;
    const isSelected = reg.id === selectedRegionId;

    const stateClasses = [
      'fn-map-region',
      isInked ? 'is-inked' : 'is-unvisited',
      isCurrent ? 'is-current' : '',
      isSelected ? 'is-selected' : '',
    ]
      .filter(Boolean)
      .join(' ');

    const currentDot = isCurrent
      ? `<circle class="fn-current-dot" cx="${reg.cx}" cy="${reg.cy - 21}" r="2.5" aria-hidden="true" />`
      : '';

    const innerContent = `
      <path class="fn-reg-shape" d="${reg.path}" />
      ${currentDot}
      <text class="fn-reg-title" x="${reg.cx}" y="${reg.cy - 3}" text-anchor="middle">
        ${reg.num}. ${reg.title}
      </text>
      <text class="fn-reg-sub" x="${reg.cx}" y="${reg.cy + 13}" text-anchor="middle">
        ${reg.mapSub}
      </text>
    `;

    if (reg.exhibits.length === 1) {
      const href = exhibitHref(reg.exhibits[0].slug);
      return `
        <a
          href="${href}"
          class="${stateClasses} fn-map-region--single"
          data-region-id="${reg.id}"
          aria-label="${reg.num}. ${reg.title} — ${reg.exhibits[0].title}${isCurrent ? ' (current)' : ''}"
        >
          ${innerContent}
        </a>
      `;
    }

    return `
      <g
        class="${stateClasses} fn-map-region--multi"
        data-region-id="${reg.id}"
        role="button"
        tabindex="0"
        aria-expanded="${isSelected ? 'true' : 'false'}"
        aria-label="${reg.num}. ${reg.title}"
      >
        ${innerContent}
      </g>
    `;
  }).join('');

  return `
    <svg
      class="fn-map-svg"
      viewBox="0 0 368 616"
      role="img"
      aria-label="Field Map"
    >
      <!-- Outer Double-Rule Cartographic Frame (Directly on Notebook Page) -->
      <g class="fn-map-frame" aria-hidden="true">
        <rect class="fn-frame-outer" x="6" y="6" width="356" height="604" rx="2" />
        <rect class="fn-frame-inner" x="11" y="11" width="346" height="594" rx="1" />

        <!-- Subtle Connecting Footpaths -->
        <g class="fn-survey-trails">
          <path d="M 142 118 C 126 126, 114 128, 104 136" />
          <path d="M 226 118 C 242 126, 254 128, 264 136" />
          <path d="M 100 234 L 100 252" />
          <path d="M 268 234 L 268 252" />
          <path d="M 177 185 L 191 185" />
          <path d="M 177 301 L 191 301" />
          <path d="M 100 350 L 99 368" />
          <path d="M 268 350 L 268 368" />
          <path d="M 175 417 L 189 417" />
          <path d="M 120 466 C 134 474, 146 477, 156 484" />
          <path d="M 248 466 C 234 474, 222 477, 212 484" />
        </g>

        <!-- Quiet Italic Bavinck Border Line -->
        <text class="fn-border-quote" x="184" y="590" text-anchor="middle">
          “Methodical science fills in the geography inside; wisdom draws the borders of the map.”
        </text>
      </g>

      <!-- 8 Minimal Connected Territories -->
      <g class="fn-map-territories">
        ${regionsMarkup}
      </g>
    </svg>
  `;
}

/**
 * Render the minimal monochrome multi-exhibit popover anchored inside the map page.
 */
export function renderRegionPickerHtml({ region, currentExhibitSlug }) {
  if (!region) return '';

  const placeAbove = region.cy > 360;
  const topPct = placeAbove
    ? Math.max(8, ((region.cy - 140) / 616) * 100)
    : Math.min(72, ((region.cy + 48) / 616) * 100);
  const leftPct = region.cx < 184 ? 6 : 36;

  const linksHtml = region.exhibits
    .map((ex) => {
      const isHere = ex.slug === currentExhibitSlug;
      const href = exhibitHref(ex.slug);
      return `
        <a class="fn-picker-link ${isHere ? 'is-here' : ''}" href="${href}">
          <span class="fn-picker-name">${ex.title}</span>
          ${isHere ? '<i class="fn-picker-here-dot" aria-hidden="true"></i>' : ''}
        </a>
      `;
    })
    .join('');

  return `
    <div
      class="fn-inline-picker"
      style="top: ${topPct.toFixed(1)}%; left: ${leftPct}%;"
      role="dialog"
      aria-label="${region.title}"
    >
      <div class="fn-picker-head">
        <span class="fn-picker-title">${region.title}</span>
        <button type="button" class="fn-picker-close" data-picker-close aria-label="Close">Close</button>
      </div>
      <div class="fn-picker-list">
        ${linksHtml}
      </div>
    </div>
  `;
}

/**
 * Render the Right Page "Proof" view: plain numbered serif lines (1.–8.)
 * separated only by subtle hairline rules. Zero badges, zero cards, zero progress bars.
 */
export function renderProofPanelHtml({ progress, currentExhibitSlug }) {
  const visitedRegions = new Set(progress.visitedRegions);
  const visitedExhibits = new Set(progress.visitedExhibits);
  const allComplete = visitedRegions.size >= NOTEBOOK_REGIONS.length;

  const lemmasHtml = NOTEBOOK_REGIONS.map((reg, idx) => {
    const numLabel = `${idx + 1}.`;
    const isInked = visitedRegions.has(reg.id);

    if (isInked) {
      // Link to the current exhibit if in this region, else a visited exhibit in this region, else first exhibit
      const matchedVisited =
        reg.exhibits.find((e) => e.slug === currentExhibitSlug) ||
        [...reg.exhibits].reverse().find((e) => visitedExhibits.has(e.slug)) ||
        reg.exhibits[0];
      const href = exhibitHref(matchedVisited.slug);

      return `
        <li class="fn-proof-row is-inked">
          <span class="fn-proof-idx">${numLabel}</span>
          <a class="fn-proof-lemma-link" href="${href}">${reg.lemma}</a>
        </li>
      `;
    }

    const href = exhibitHref(reg.exhibits[0].slug);
    return `
      <li class="fn-proof-row is-unvisited">
        <span class="fn-proof-idx">${numLabel}</span>
        <span class="fn-proof-unvisited">
          <span class="fn-proof-dash" aria-hidden="true">—</span>
          <a class="fn-proof-topic-link" href="${href}">${reg.title}</a>
        </span>
      </li>
    `;
  }).join('');

  const sealHtml = allComplete
    ? `
      <footer class="fn-thesis-seal">
        <blockquote class="fn-seal-quote">
          “Methodical science fills in the geography inside; wisdom draws the borders of the map.”
        </blockquote>
        <p class="fn-seal-sub">
          Inside verified borders, search compounds; when borders compress reality, only living contact with the world and the Good keeps “better” honest.
        </p>
      </footer>
    `
    : '';

  return `
    <div class="fn-proof-wrap">
      <ol class="fn-proof-list">
        ${lemmasHtml}
      </ol>
      ${sealHtml}
    </div>
  `;
}
