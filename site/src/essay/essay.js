import { CITATIONS, CITATION_MAP } from './citations.js';

const MAX_CONCURRENT_WEBGL = 2;
const HOVER_BRIDGE_MS = 180;
const MOBILE_BREAKPOINT = 768;

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getPreservedViewParam() {
  if (typeof window === 'undefined') return null;
  return new URLSearchParams(window.location.search).get('view');
}

function appendViewIfPresent(rawUrl, viewVal) {
  if (!viewVal || !rawUrl) return rawUrl;
  if (
    rawUrl.startsWith('#') ||
    rawUrl.startsWith('http://') ||
    rawUrl.startsWith('https://') ||
    rawUrl.startsWith('mailto:')
  ) {
    return rawUrl;
  }
  const [baseAndQuery, hash = ''] = rawUrl.split('#');
  const sep = baseAndQuery.includes('?') ? '&' : '?';
  if (baseAndQuery.includes('view=')) return rawUrl;
  return `${baseAndQuery}${sep}view=${encodeURIComponent(viewVal)}${hash ? `#${hash}` : ''}`;
}

function cleanVenueForMeta(venue, year) {
  const v = String(venue || '').trim();
  if (!v) return '';
  // Avoid repeating e.g. "2026 · Dec 2026 · Working Paper III"
  const stripped = v.replace(/^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+\d{4}\s*·\s*/i, '');
  if (stripped && year && v.includes(String(year))) {
    return stripped;
  }
  return v;
}

function renderDocumentPreviewHtml(cite) {
  const isExternal = Boolean(cite.url && /^https?:\/\//i.test(cite.url));
  const targetAttrs = isExternal ? ' target="_blank" rel="noopener"' : '';
  const masthead = String(cite.venue || '').split('·')[0].trim() || cite.year;

  const typesetHtml = `
    <div class="cite-typeset-page" aria-hidden="true">
      <div class="cite-ts-masthead">${escapeHtml(masthead)}</div>
      <div class="cite-ts-title">${escapeHtml(cite.title)}</div>
      <div class="cite-ts-author">${escapeHtml(cite.shortAuthor)} · ${escapeHtml(cite.year)}</div>
      <div class="cite-ts-cols">
        <div class="cite-ts-col">
          <span class="is-lead" style="width: 100%"></span>
          <span style="width: 92%"></span>
          <span style="width: 97%"></span>
          <span style="width: 85%"></span>
          <span style="width: 62%; margin-bottom: 2px"></span>
          <span style="width: 96%"></span>
          <span style="width: 90%"></span>
          <span style="width: 74%"></span>
        </div>
        <div class="cite-ts-col">
          <span style="width: 94%"></span>
          <span style="width: 100%"></span>
          <span style="width: 88%"></span>
          <span style="width: 93%"></span>
          <span style="width: 58%; margin-bottom: 2px"></span>
          <span style="width: 98%"></span>
          <span style="width: 86%"></span>
          <span style="width: 68%"></span>
        </div>
      </div>
      <div class="cite-ts-folio">— 1 —</div>
    </div>
  `;

  // Lazy-loaded ONLY when hovered/tapped (never mounted in page DOM on initial load)
  const pdfImgHtml = cite.thumb
    ? `<img class="cite-pdf-img" src="${escapeHtml(cite.thumb)}" alt="First page preview of ${escapeHtml(cite.title)}" decoding="async" />`
    : '';

  const innerHtml = `
    ${typesetHtml}
    ${pdfImgHtml}
    <span class="cite-thumb-crease" aria-hidden="true"></span>
  `;

  if (cite.url) {
    return `<a class="cite-thumb-frame" data-has-pdf="${cite.thumb ? '1' : '0'}" href="${escapeHtml(cite.url)}"${targetAttrs} aria-label="Open ${escapeHtml(cite.title)}">${innerHtml}</a>`;
  }
  return `<div class="cite-thumb-frame" data-has-pdf="${cite.thumb ? '1' : '0'}">${innerHtml}</div>`;
}

function bindPreviewImgFallback(rootEl) {
  if (!rootEl) return;
  const img = rootEl.querySelector('.cite-pdf-img');
  if (!img) return;
  img.addEventListener(
    'error',
    () => {
      const frame = img.closest('.cite-thumb-frame');
      if (frame) frame.dataset.fallback = '1';
    },
    { once: true }
  );
}

function renderPopoverInnerHtml(cite) {
  const isExternal = Boolean(cite.url && /^https?:\/\//i.test(cite.url));
  const targetAttrs = isExternal ? ' target="_blank" rel="noopener"' : '';
  const authorDisplay = cite.authors && cite.authors.length <= 54 ? cite.authors : cite.shortAuthor;
  const venueDisplay = cleanVenueForMeta(cite.venue, cite.year);

  const openActionHtml = cite.url
    ? `<a class="cite-pop-open" href="${escapeHtml(cite.url)}"${targetAttrs}>Open paper ↗</a>`
    : `<span class="cite-pop-print">Archival print edition</span>`;

  const selfNoteHtml = cite.selfNote
    ? `<p class="cite-pop-self-note">${escapeHtml(cite.selfNote)}</p>`
    : '';

  return `
    <div class="cite-pop-grid">
      ${renderDocumentPreviewHtml(cite)}
      <div class="cite-pop-body">
        <div class="cite-pop-meta">
          <span class="cite-pop-ref">[${escapeHtml(cite.id)}]</span>
          <span aria-hidden="true"> · </span>
          <span>${escapeHtml(authorDisplay)}</span>
          <span aria-hidden="true"> · </span>
          <span>${escapeHtml(cite.year)}</span>
          ${venueDisplay ? `<span aria-hidden="true"> · </span><span>${escapeHtml(venueDisplay)}</span>` : ''}
        </div>
        <h4 class="cite-pop-title">${escapeHtml(cite.title)}</h4>
        <p class="cite-pop-abstract">${escapeHtml(cite.abstract)}</p>
        ${selfNoteHtml}
        <div class="cite-pop-actions">
          ${openActionHtml}
          <a class="cite-pop-jump" href="#ref-${escapeHtml(cite.id)}" data-cite-jump="${escapeHtml(cite.id)}">References ↓</a>
        </div>
      </div>
    </div>
  `;
}

function renderSourceRowHtml(cite) {
  const isExternal = Boolean(cite.url && /^https?:\/\//i.test(cite.url));
  const targetAttrs = isExternal ? ' target="_blank" rel="noopener"' : '';
  const titleHtml = cite.url
    ? `<a href="${escapeHtml(cite.url)}"${targetAttrs}><strong>${escapeHtml(cite.title)}</strong></a>`
    : `<strong>${escapeHtml(cite.title)}</strong>`;

  const extrasHtml = Array.isArray(cite.extraLinks) && cite.extraLinks.length
    ? ' · ' +
      cite.extraLinks
        .map(
          (ex) =>
            `<a href="${escapeHtml(ex.url)}" target="_blank" rel="noopener">${escapeHtml(ex.label)}</a>`
        )
        .join(' · ')
    : '';

  const selfBadge = cite.isSelf
    ? ` <span style="color: var(--amber-ink); font-family: var(--font-mono); font-size: 11.5px;">(Working Paper — check our Lean 4 code &amp; null results)</span>`
    : '';

  return `
    <li class="source-row" id="ref-${escapeHtml(cite.id)}" data-ref-id="${escapeHtml(cite.id)}">
      <span class="source-ref-id">[${escapeHtml(cite.id)}]</span>
      <span class="source-body">
        ${escapeHtml(cite.authors)} (${escapeHtml(cite.year)}). ${titleHtml}. <em>${escapeHtml(cite.venue)}</em>.${extrasHtml}${selfBadge}
      </span>
    </li>
  `;
}

function bootUnifiedEssay() {
  const viewParam = getPreservedViewParam();

  // 1. Preserve ?view= param ONLY when present on page URL
  if (viewParam) {
    document.querySelectorAll('a[href]').forEach((a) => {
      const href = a.getAttribute('href');
      const updated = appendViewIfPresent(href, viewParam);
      if (updated !== href) a.setAttribute('href', updated);
    });
  }

  // 2. Populate Full 65-Source Reference Index & Filter
  const sourcesListEl = document.getElementById('sources-list');
  const sourcesFilterEl = document.getElementById('sources-filter');
  const sourcesCountEl = document.getElementById('sources-count');

  if (sourcesListEl) {
    sourcesListEl.innerHTML = CITATIONS.map((cite) => {
      const c = viewParam && cite.url ? { ...cite, url: appendViewIfPresent(cite.url, viewParam) } : cite;
      return renderSourceRowHtml(c);
    }).join('');
  }

  function applySourcesFilter() {
    if (!sourcesFilterEl || !sourcesListEl) return;
    const rows = Array.from(sourcesListEl.querySelectorAll('.source-row'));
    const q = sourcesFilterEl.value.trim().toLowerCase();
    let shown = 0;
    for (const row of rows) {
      const match = !q || row.textContent.toLowerCase().includes(q);
      row.hidden = !match;
      if (match) shown += 1;
    }
    if (sourcesCountEl) {
      sourcesCountEl.textContent = q ? `${shown} of ${CITATIONS.length}` : `${CITATIONS.length} papers`;
    }
  }

  if (sourcesFilterEl && sourcesListEl) {
    sourcesFilterEl.addEventListener('input', applySourcesFilter);
  }

  function ensureRefVisible(refId) {
    if (!sourcesFilterEl || !sourcesListEl || !sourcesFilterEl.value) return;
    const targetRow = document.getElementById(`ref-${refId}`);
    if (targetRow && targetRow.hidden) {
      sourcesFilterEl.value = '';
      applySourcesFilter();
    }
  }

  // 3. Smart Lazy Loading, Off-Screen Pause & WebGL Context Cap (max 2 WebGL)
  const iframes = Array.from(document.querySelectorAll('.learnable-iframe'));
  const inMountZone = new Set();
  const mountedWebgl = new Set();
  const visibilityEvents = [];

  function viewportCenterDistance(el) {
    const r = el.getBoundingClientRect();
    const vh = window.innerHeight || 900;
    if (r.bottom >= 0 && r.top <= vh) {
      const mid = 0.5 * (r.top + r.bottom);
      return Math.abs(mid - 0.5 * vh) * 0.25;
    }
    return r.bottom < 0 ? -r.bottom + vh * 0.5 : r.top - vh + vh * 0.5;
  }

  function postVisibility(iframe, explicitVisible = null) {
    if (iframe.dataset.mounted !== '1') return;
    const win = iframe.contentWindow;
    if (!win || typeof win.postMessage !== 'function') return;
    const isVisible =
      explicitVisible !== null
        ? Boolean(explicitVisible)
        : iframe.dataset.inView === '1' && !document.hidden;

    iframe.dataset.lastPostedVisible = isVisible ? '1' : '0';
    visibilityEvents.push({
      slot: iframe.dataset.slot || '',
      visible: isVisible,
      ts: Math.round(performance.now()),
    });
    if (visibilityEvents.length > 160) visibilityEvents.shift();

    try {
      win.postMessage({ type: 'betterness-visibility', visible: isVisible }, '*');
    } catch {
      // Ignore transient frame navigation errors
    }
  }

  function injectSeamlessEmbedPolish(iframe) {
    if (iframe.dataset.fullscreen === '1') return;
    try {
      const doc = iframe.contentDocument;
      if (!doc || !doc.head) return;
      if (doc.head.querySelector('style[data-essay-seam]')) return;
      const bg = iframe.dataset.theme === 'blackboard' ? '#121418' : '#F6F2EA';
      const style = doc.createElement('style');
      style.setAttribute('data-essay-seam', '1');
      style.textContent = `
        html[data-embed="1"],
        html[data-embed="1"] body,
        html[data-embed="1"] .stage-col {
          background: ${bg} !important;
          --bg: ${bg} !important;
        }
        html[data-embed="1"],
        html[data-embed="1"] body {
          overflow-y: hidden !important;
        }
        @media (max-width: 520px) {
          html[data-embed="1"] .stage-col {
            padding-inline: 10px !important;
          }
          html[data-embed="1"] .channel-group,
          html[data-embed="1"] .rulebook-group {
            flex-wrap: wrap !important;
            justify-content: center !important;
          }
        }
      `;
      doc.head.appendChild(style);
    } catch {
      // Ignore cross-origin or about:blank
    }
  }

  function unmountWebglIframe(victim) {
    postVisibility(victim, false);
    mountedWebgl.delete(victim);
    victim.dataset.mounted = '0';
    const stageEl = victim.closest('.learnable-stage');
    if (stageEl) stageEl.dataset.loaded = '0';
    victim.src = 'about:blank';
  }

  function mountIframe(iframe) {
    if (iframe.dataset.mounted === '1') return true;
    const rawTargetSrc = iframe.dataset.src;
    if (!rawTargetSrc) return false;

    if (iframe.dataset.webgl === '1') {
      const incomingDist = viewportCenterDistance(iframe);
      while (mountedWebgl.size >= MAX_CONCURRENT_WEBGL) {
        let farthest = null;
        let farthestDist = -1;
        for (const cand of mountedWebgl) {
          const d = viewportCenterDistance(cand);
          if (d > farthestDist) {
            farthestDist = d;
            farthest = cand;
          }
        }
        if (!farthest) break;
        // Never evict an on-screen WebGL exhibit that is closer to viewport center than incoming pre-load
        if (farthest.dataset.inView === '1' && farthestDist <= incomingDist) {
          return false;
        }
        unmountWebglIframe(farthest);
      }
      mountedWebgl.add(iframe);
    }

    iframe.dataset.mounted = '1';
    iframe.src = appendViewIfPresent(rawTargetSrc, viewParam);
    return true;
  }

  function reconcileMountZone() {
    if (!inMountZone.size) return;
    const candidates = Array.from(inMountZone).sort(
      (a, b) => viewportCenterDistance(a) - viewportCenterDistance(b)
    );
    for (const iframe of candidates) {
      if (iframe.dataset.mounted !== '1') {
        mountIframe(iframe);
      }
    }
  }

  for (const iframe of iframes) {
    iframe.addEventListener('load', () => {
      if (iframe.dataset.mounted !== '1') return;
      const href = iframe.getAttribute('src') || '';
      if (!href || href === 'about:blank') return;

      injectSeamlessEmbedPolish(iframe);
      const stageEl = iframe.closest('.learnable-stage');
      if (stageEl) stageEl.dataset.loaded = '1';

      postVisibility(iframe);
      requestAnimationFrame(() => postVisibility(iframe));
    });
  }

  let postResizeVisRaf = null;
  function refreshMountedVisibilityAfterLayoutShift() {
    if (postResizeVisRaf !== null) return;
    postResizeVisRaf = requestAnimationFrame(() => {
      postResizeVisRaf = null;
      const vh = window.innerHeight || 900;
      for (const f of iframes) {
        if (f.dataset.mounted !== '1') continue;
        const r = f.getBoundingClientRect();
        const visiblePx = Math.min(r.bottom, vh) - Math.max(r.top, 0);
        const h = Math.max(1, r.height);
        const nextInView = visiblePx > 0 && visiblePx / h >= 0.02;
        f.dataset.inView = nextInView ? '1' : '0';
        postVisibility(f);
      }
    });
  }

  // Inbound auto-resize height listener matching strictly by event.source
  // Do NOT override full-screen viewport height on iframes marked data-fullscreen="1"!
  window.addEventListener('message', (event) => {
    const data = event?.data;
    if (!data || typeof data !== 'object') return;
    if (data.type === 'betterness-height' && Number.isFinite(data.height)) {
      const targetIframe = iframes.find((f) => f.contentWindow === event.source);
      if (!targetIframe || targetIframe.dataset.mounted !== '1') return;
      if (targetIframe.dataset.fullscreen === '1') return;
      const nextH = Math.max(240, Math.ceil(data.height));
      targetIframe.style.height = `${nextH}px`;
      refreshMountedVisibilityAfterLayoutShift();
    }
  });

  // Mount Observer (600px rootMargin)
  const mountObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          inMountZone.add(entry.target);
        } else {
          inMountZone.delete(entry.target);
        }
      }
      reconcileMountZone();
    },
    { rootMargin: '600px 0px' }
  );

  // Visibility / Pause Observer (threshold: 0.02)
  const visibilityObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        const iframe = entry.target;
        const nextInView = entry.isIntersecting && entry.intersectionRatio >= 0.02;
        iframe.dataset.inView = nextInView ? '1' : '0';
        if (iframe.dataset.mounted === '1') {
          postVisibility(iframe);
        }
      }
    },
    { threshold: [0, 0.02, 0.25] }
  );

  for (const iframe of iframes) {
    mountObserver.observe(iframe);
    visibilityObserver.observe(iframe);
  }

  document.addEventListener('visibilitychange', () => {
    for (const iframe of iframes) {
      if (iframe.dataset.mounted === '1') {
        postVisibility(iframe);
      }
    }
  });

  // 4. Anchored Inline Citation Hover Card (#cite-popover) + Mobile Bottom Sheet (< 768px)
  const citePopoverEl = document.getElementById('cite-popover');
  const mobileSheetEl = document.getElementById('mobile-cite-sheet');
  const mobileCardMount = document.getElementById('mobile-cite-mount');

  let activePopoverRef = null;
  let activeAnchorEl = null;
  let closePopoverTimer = null;
  let lastPointerPos = { x: -999, y: -999 };
  let escDismissPos = null;

  window.addEventListener(
    'pointermove',
    (e) => {
      lastPointerPos = { x: e.clientX, y: e.clientY };
      if (
        escDismissPos &&
        (Math.abs(e.clientX - escDismissPos.x) > 1 || Math.abs(e.clientY - escDismissPos.y) > 1)
      ) {
        escDismissPos = null;
      }
    },
    { passive: true }
  );

  function getCitationForUI(refId) {
    const raw = CITATION_MAP.get(refId);
    if (!raw) return null;
    if (viewParam && raw.url) {
      return { ...raw, url: appendViewIfPresent(raw.url, viewParam) };
    }
    return raw;
  }

  function cancelClosePopover() {
    if (closePopoverTimer !== null) {
      clearTimeout(closePopoverTimer);
      closePopoverTimer = null;
    }
  }

  function positionPopover() {
    if (!citePopoverEl || citePopoverEl.hidden || !activeAnchorEl) return;
    const vw = document.documentElement.clientWidth || window.innerWidth || 1440;
    const vh = window.innerHeight || 900;
    const linkRect = activeAnchorEl.getBoundingClientRect();

    if (linkRect.bottom < 44 || linkRect.top > vh) {
      closePopoverNow();
      return;
    }

    const popW = citePopoverEl.offsetWidth || 462;
    const popH = citePopoverEl.offsetHeight || 190;
    const edgePad = 12;
    const topPad = 52;
    const gap = 10;

    const anchorCenterX = linkRect.left + linkRect.width * 0.5;
    const maxLeft = Math.max(edgePad, vw - popW - edgePad);
    const clampedLeft = Math.round(
      Math.min(maxLeft, Math.max(edgePad, anchorCenterX - popW * 0.5))
    );
    const arrowX = Math.round(
      Math.min(popW - 18, Math.max(18, anchorCenterX - clampedLeft))
    );

    const aboveTop = Math.round(linkRect.top - popH - gap);
    const belowTop = Math.round(linkRect.bottom + gap);

    let placement = 'above';
    let clampedTop = aboveTop;

    if (aboveTop < topPad) {
      const spaceBelow = vh - linkRect.bottom;
      const spaceAbove = linkRect.top - 44;
      if (belowTop + popH <= vh - edgePad || spaceBelow >= spaceAbove) {
        placement = 'below';
        clampedTop = Math.max(topPad, Math.min(belowTop, vh - popH - edgePad));
      } else {
        placement = 'above';
        clampedTop = Math.max(edgePad, Math.min(aboveTop, vh - popH - edgePad));
      }
    } else if (clampedTop + popH > vh - edgePad) {
      clampedTop = Math.max(edgePad, vh - popH - edgePad);
    }

    citePopoverEl.dataset.placement = placement;
    citePopoverEl.style.left = `${clampedLeft}px`;
    citePopoverEl.style.top = `${clampedTop}px`;
    citePopoverEl.style.setProperty('--arrow-x', `${arrowX}px`);
  }

  function openPopover(refId, anchorEl) {
    if (!citePopoverEl || !anchorEl) return;
    const cite = getCitationForUI(refId);
    if (!cite) return;

    cancelClosePopover();

    if (activeAnchorEl && activeAnchorEl !== anchorEl) {
      activeAnchorEl.classList.remove('is-active');
    }
    activeAnchorEl = anchorEl;
    activeAnchorEl.classList.add('is-active');

    if (activePopoverRef !== refId || citePopoverEl.hidden) {
      activePopoverRef = refId;
      citePopoverEl.dataset.activeRef = refId;
      citePopoverEl.innerHTML = renderPopoverInnerHtml(cite);
      bindPreviewImgFallback(citePopoverEl);
      citePopoverEl.hidden = false;
    }

    positionPopover();
    requestAnimationFrame(() => {
      if (!citePopoverEl.hidden) {
        citePopoverEl.classList.add('is-open');
      }
    });
  }

  function closePopoverNow() {
    cancelClosePopover();
    if (activeAnchorEl) {
      activeAnchorEl.classList.remove('is-active');
      activeAnchorEl = null;
    }
    activePopoverRef = null;
    if (citePopoverEl) {
      citePopoverEl.classList.remove('is-open');
      citePopoverEl.hidden = true;
      delete citePopoverEl.dataset.activeRef;
    }
  }

  function scheduleClosePopover(delayMs = HOVER_BRIDGE_MS) {
    cancelClosePopover();
    closePopoverTimer = setTimeout(() => {
      closePopoverTimer = null;
      closePopoverNow();
    }, delayMs);
  }

  if (citePopoverEl) {
    citePopoverEl.addEventListener('mouseenter', () => {
      cancelClosePopover();
    });

    citePopoverEl.addEventListener('mouseleave', () => {
      scheduleClosePopover(HOVER_BRIDGE_MS);
    });

    citePopoverEl.addEventListener('focusin', () => {
      cancelClosePopover();
    });

    citePopoverEl.addEventListener('focusout', (e) => {
      if (
        !citePopoverEl.contains(e.relatedTarget) &&
        e.relatedTarget !== activeAnchorEl
      ) {
        scheduleClosePopover(HOVER_BRIDGE_MS);
      }
    });

    citePopoverEl.addEventListener('click', (e) => {
      const jumpLink = e.target.closest('[data-cite-jump]');
      if (jumpLink) {
        ensureRefVisible(jumpLink.dataset.citeJump || '');
        closePopoverNow();
      }
    });
  }

  // Mobile Bottom Citation Sheet (< 768px) with exact same PDF preview + rich metadata
  function openMobileCiteSheet(refId) {
    const cite = getCitationForUI(refId);
    if (!cite || !mobileSheetEl || !mobileCardMount) return;

    const isExternal = Boolean(cite.url && /^https?:\/\//i.test(cite.url));
    const targetAttrs = isExternal ? ' target="_blank" rel="noopener"' : '';
    const authorDisplay = cite.authors && cite.authors.length <= 44 ? cite.authors : cite.shortAuthor;
    const venueDisplay = cleanVenueForMeta(cite.venue, cite.year);

    const openHtml = cite.url
      ? `<a class="cite-pop-open" href="${escapeHtml(cite.url)}"${targetAttrs}>Open paper ↗</a>`
      : `<span class="cite-pop-print">Archival print edition</span>`;

    const selfHtml = cite.selfNote
      ? `<p class="mobile-cite-self">${escapeHtml(cite.selfNote)}</p>`
      : '';

    mobileCardMount.innerHTML = `
      <div class="mobile-cite-top">
        <span class="mobile-cite-meta">
          <span class="cite-pop-ref">[${escapeHtml(cite.id)}]</span> · ${escapeHtml(authorDisplay)} · ${escapeHtml(cite.year)}
        </span>
        <button type="button" class="mobile-cite-close" data-mobile-cite-close aria-label="Close citation preview">×</button>
      </div>
      <div class="mobile-cite-row">
        ${renderDocumentPreviewHtml(cite)}
        <div class="mobile-cite-main">
          <h4 class="mobile-cite-title">${escapeHtml(cite.title)}</h4>
          ${venueDisplay ? `<div class="mobile-cite-venue">${escapeHtml(venueDisplay)}</div>` : ''}
          <p class="mobile-cite-abstract">${escapeHtml(cite.abstract)}</p>
        </div>
      </div>
      ${selfHtml}
      <div class="mobile-cite-actions">
        ${openHtml}
        <a class="cite-pop-jump" href="#ref-${escapeHtml(cite.id)}" data-mobile-cite-jump="${escapeHtml(cite.id)}">References ↓</a>
      </div>
    `;
    bindPreviewImgFallback(mobileCardMount);
    mobileSheetEl.hidden = false;
    activePopoverRef = refId;
  }

  function closeMobileCiteSheet() {
    if (mobileSheetEl && !mobileSheetEl.hidden) {
      mobileSheetEl.hidden = true;
      if (!activeAnchorEl) {
        activePopoverRef = null;
      }
    }
  }

  if (mobileSheetEl) {
    mobileSheetEl.addEventListener('click', (e) => {
      const jumpEl = e.target.closest('[data-mobile-cite-jump]');
      if (jumpEl) {
        ensureRefVisible(jumpEl.dataset.mobileCiteJump || '');
        closeMobileCiteSheet();
        return;
      }
      if (
        e.target.matches('[data-mobile-cite-scrim]') ||
        e.target.closest('[data-mobile-cite-close]')
      ) {
        closeMobileCiteSheet();
      }
    });
  }

  // Wire all inline <a class="cite" data-ref="..."> citations
  const inlineCites = Array.from(document.querySelectorAll('a.cite[data-ref]'));
  for (const citeLink of inlineCites) {
    const refId = citeLink.dataset.ref;
    if (!refId) continue;

    citeLink.addEventListener('mouseenter', (e) => {
      if (
        escDismissPos &&
        Math.abs(e.clientX - escDismissPos.x) <= 1 &&
        Math.abs(e.clientY - escDismissPos.y) <= 1
      ) {
        return;
      }
      escDismissPos = null;
      if (window.innerWidth >= MOBILE_BREAKPOINT) {
        openPopover(refId, citeLink);
      }
    });

    citeLink.addEventListener('mouseleave', () => {
      if (window.innerWidth >= MOBILE_BREAKPOINT) {
        scheduleClosePopover(HOVER_BRIDGE_MS);
      }
    });

    citeLink.addEventListener('focus', () => {
      if (window.innerWidth >= MOBILE_BREAKPOINT) {
        openPopover(refId, citeLink);
      }
    });

    citeLink.addEventListener('blur', (e) => {
      if (window.innerWidth >= MOBILE_BREAKPOINT) {
        if (citePopoverEl && citePopoverEl.contains(e.relatedTarget)) {
          cancelClosePopover();
        } else {
          scheduleClosePopover(HOVER_BRIDGE_MS);
        }
      }
    });

    citeLink.addEventListener('click', (e) => {
      if (window.innerWidth < MOBILE_BREAKPOINT) {
        e.preventDefault();
        closePopoverNow();
        openMobileCiteSheet(refId);
      } else {
        ensureRefVisible(refId);
        closePopoverNow();
      }
    });
  }

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      escDismissPos = { ...lastPointerPos };
      closePopoverNow();
      closeMobileCiteSheet();
    }
  });

  // 5. Top Rail Active Highlight + Progress Bar + Popover Repositioning on Scroll/Resize
  const progressBarEl = document.getElementById('essay-progress-bar');
  const railLinks = Array.from(document.querySelectorAll('.rail-link[data-nav-target]'));

  const navTargets = railLinks
    .map((link) => {
      const id = link.getAttribute('data-nav-target');
      const el = id ? document.getElementById(id) : null;
      return el ? { link, id, el } : null;
    })
    .filter(Boolean);

  let scrollTicking = false;

  function syncScrollTelemetry() {
    scrollTicking = false;
    const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
    const vh = window.innerHeight || 900;
    const docHeight = Math.max(1, document.documentElement.scrollHeight - vh);
    const pct = Math.max(0, Math.min(100, (scrollTop / docHeight) * 100));
    if (progressBarEl) {
      progressBarEl.style.width = `${pct.toFixed(2)}%`;
    }

    // Active top-rail link
    let activeNavId = null;
    const triggerY = scrollTop + vh * 0.28;
    for (const item of navTargets) {
      const top = item.el.getBoundingClientRect().top + scrollTop;
      if (triggerY >= top) {
        activeNavId = item.id;
      }
    }
    for (const item of navTargets) {
      item.link.classList.toggle('is-active', item.id === activeNavId);
    }

    // Keep open inline popover anchored smoothly on scroll/resize
    if (citePopoverEl && !citePopoverEl.hidden && activeAnchorEl) {
      if (window.innerWidth < MOBILE_BREAKPOINT) {
        closePopoverNow();
      } else {
        positionPopover();
      }
    }

    // Re-evaluate unmounted WebGL candidates inside mount zone on scroll
    reconcileMountZone();
  }

  window.addEventListener(
    'scroll',
    () => {
      if (!scrollTicking) {
        scrollTicking = true;
        requestAnimationFrame(syncScrollTelemetry);
      }
    },
    { passive: true }
  );

  window.addEventListener('resize', () => {
    if (!scrollTicking) {
      scrollTicking = true;
      requestAnimationFrame(syncScrollTelemetry);
    }
  });

  syncScrollTelemetry();

  // Diagnostic API for automated Playwright verification
  window.__ESSAY_DIAG__ = {
    hasDeskStack: () => Boolean(document.getElementById('desk-stack')),
    getActivePopoverRef: () => activePopoverRef,
    getActivePeekRef: () => activePopoverRef,
    getTotalSlots: () => iframes.length,
    getMountedSlots: () =>
      iframes.filter((f) => f.dataset.mounted === '1').map((f) => f.dataset.slot),
    getMountedWebglSlots: () =>
      iframes
        .filter((f) => f.dataset.webgl === '1' && f.dataset.mounted === '1')
        .map((f) => f.dataset.slot),
    getSlotInfo: (slotId) => {
      const f = iframes.find((el) => el.dataset.slot === slotId);
      if (!f) return null;
      const r = f.getBoundingClientRect();
      return {
        slot: f.dataset.slot,
        mounted: f.dataset.mounted === '1',
        inView: f.dataset.inView === '1',
        fullscreen: f.dataset.fullscreen === '1',
        lastPostedVisible: f.dataset.lastPostedVisible === '1',
        width: Math.round(r.width),
        height: Math.round(r.height),
        src: f.getAttribute('src') || '',
      };
    },
    getVisibilityEvents: () => [...visibilityEvents],
  };
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootUnifiedEssay, { once: true });
} else {
  bootUnifiedEssay();
}
