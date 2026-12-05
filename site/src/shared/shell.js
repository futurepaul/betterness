import {
  NOTEBOOK_REGIONS,
  detectCurrentExhibit,
  loadNotebookProgress,
  preserveQueryOnLinks,
  recordExhibitVisit,
  renderFieldMapSvg,
  renderProofPanelHtml,
  renderRegionPickerHtml,
  withPreservedQuery,
} from './notebookMap.js';

const SPEAKER_SVG = `<svg class="listen-icon" width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6.2H5.2L8.8 3.2V12.8L5.2 9.8H2.5V6.2Z"/><path d="M11.2 5.4C12 6.2 12.4 7.1 12.4 8C12.4 8.9 12 9.8 11.2 10.6"/></svg>`;

function isEmbedQuery() {
  return (
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('embed') === '1'
  );
}

if (isEmbedQuery() && typeof document !== 'undefined') {
  document.documentElement.dataset.embed = '1';
}

/**
 * Calm click-to-listen placard controller + Bavinck's Field Notebook Shell
 * (State A: Calm Reading Sidebar · State B: Two-Page Field Map & Proof Spread · State C: Hidden Full-Bleed).
 */
export function initExhibitShell({ voUrl = null } = {}) {
  const isEmbed = isEmbedQuery();
  if (isEmbed && typeof document !== 'undefined') {
    document.documentElement.dataset.embed = '1';
  }

  // 1. Preserve ?view= query params on all existing relative exhibit links
  preserveQueryOnLinks(document);

  const { region: currentRegion, exhibit: currentExhibit } = detectCurrentExhibit();

  // Featherweight inline-embed mode: skip Field Notebook DOM & report stage height to parent
  if (isEmbed && typeof window !== 'undefined') {
    const observeTarget = document.querySelector('.stage-inner') || document.body;
    let lastPostedHeight = -1;
    let rafPending = false;

    const measureAndPost = () => {
      rafPending = false;
      if (!observeTarget) return;
      const rect = observeTarget.getBoundingClientRect();
      const height = Math.ceil(rect.height + 32);
      if (height <= 0) return;
      if (lastPostedHeight < 0 || Math.abs(height - lastPostedHeight) >= 2) {
        lastPostedHeight = height;
        if (window.parent && typeof window.parent.postMessage === 'function') {
          window.parent.postMessage(
            {
              type: 'betterness-height',
              slug: currentExhibit.slug,
              height,
            },
            '*'
          );
        }
      }
    };

    const schedulePost = () => {
      if (rafPending) return;
      rafPending = true;
      window.requestAnimationFrame(measureAndPost);
    };

    if (typeof ResizeObserver !== 'undefined' && observeTarget) {
      const ro = new ResizeObserver(schedulePost);
      ro.observe(observeTarget);
    }
    window.addEventListener('resize', schedulePost);
    window.addEventListener('load', schedulePost, { once: true });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(schedulePost).catch(() => {});
    }
    schedulePost();

    return { stopSpeaking: () => {}, speakFrom: () => {} };
  }

  const layout = document.querySelector('.exhibit-layout');
  const placard = document.querySelector('.placard');
  const listenBtn = document.querySelector('[data-listen]');
  const prose = document.querySelector('.placard-prose');
  const paragraphs = prose ? Array.from(prose.querySelectorAll('p')) : [];

  // 2. Record progressive cartography visit in localStorage (`betterness_notebook_v1`)
  let progress = recordExhibitVisit(currentExhibit.slug, currentRegion.id);

  // --- Speech / Read-Aloud Controller (synced across State A & State B) ---
  let speaking = false;
  let speakingIdx = -1;
  let audioEl = null;
  let spreadListenBtn = null;
  let spreadParagraphs = [];

  function syncParagraphHighlight() {
    paragraphs.forEach((p, i) => p.classList.toggle('is-speaking', speaking && i === speakingIdx));
    spreadParagraphs.forEach((p, i) => p.classList.toggle('is-speaking', speaking && i === speakingIdx));
  }

  function updateListenButtons() {
    const label = speaking ? 'Stop' : 'Listen';
    for (const btn of [listenBtn, spreadListenBtn]) {
      if (!btn) continue;
      btn.setAttribute('aria-pressed', String(speaking));
      btn.innerHTML = `${SPEAKER_SVG}<span>${label}</span>`;
    }
  }

  function stopSpeaking() {
    speaking = false;
    speakingIdx = -1;
    syncParagraphHighlight();
    if (audioEl) {
      audioEl.pause();
      audioEl.currentTime = 0;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    updateListenButtons();
  }

  function speakFrom(startIdx = 0) {
    stopSpeaking();
    if (voUrl) {
      if (!audioEl) {
        audioEl = new Audio(voUrl);
        audioEl.addEventListener('ended', stopSpeaking);
      }
      speaking = true;
      updateListenButtons();
      audioEl.play().catch(stopSpeaking);
      return;
    }

    if (typeof window === 'undefined' || !('speechSynthesis' in window) || !paragraphs.length) {
      return;
    }

    speaking = true;
    updateListenButtons();

    let cursor = startIdx;
    const next = () => {
      if (!speaking || cursor >= paragraphs.length) {
        stopSpeaking();
        return;
      }
      speakingIdx = cursor++;
      syncParagraphHighlight();
      const utter = new SpeechSynthesisUtterance(paragraphs[speakingIdx].innerText.trim());
      utter.rate = 0.98;
      utter.onend = next;
      utter.onerror = stopSpeaking;
      window.speechSynthesis.speak(utter);
    };
    next();
  }

  if (listenBtn) {
    listenBtn.addEventListener('click', () => {
      if (speaking) stopSpeaking();
      else speakFrom(0);
    });
  }

  paragraphs.forEach((p, idx) => {
    p.title = 'Click to listen';
    p.addEventListener('click', () => {
      if (speaking && speakingIdx === idx) {
        stopSpeaking();
      } else {
        speakFrom(idx);
      }
    });
  });

  window.addEventListener('beforeunload', stopSpeaking);
  updateListenButtons();

  // --- Strip Redundant Chrome & Inject Bavinck's Field Notebook UI ---
  if (placard && layout && !placard.dataset.fnReady) {
    placard.dataset.fnReady = 'true';

    const placardTop = placard.querySelector('.placard-top');
    const placardFooter = placard.querySelector('.placard-footer');
    const backLink = placard.querySelector('.back-link');
    const exhibitKindEl = placard.querySelector('.exhibit-kind');
    const titleText = placard.querySelector('.placard-title')?.textContent?.trim() || currentExhibit.title;

    // Remove redundant eyebrows and related-exhibits footer across all 14 pages
    exhibitKindEl?.remove();
    placardFooter?.remove();

    // Keep `← Index` quiet & preserving query string
    if (backLink) {
      backLink.textContent = '← Index';
      backLink.setAttribute('href', withPreservedQuery(backLink.getAttribute('href') || '../'));
    }

    // Quiet `Map` and `Hide` controls in `.placard-top`
    let mapOpenBtn = null;
    let hideSidebarBtn = null;
    if (placardTop) {
      const controlsWrap = document.createElement('div');
      controlsWrap.className = 'fn-top-controls';
      controlsWrap.innerHTML = `
        <button
          type="button"
          class="fn-map-btn"
          id="fn-open-map-btn"
          aria-expanded="false"
          title="Open Field Map (M)"
        >Map</button>
        <button
          type="button"
          class="fn-hide-btn"
          id="fn-hide-sidebar-btn"
          aria-label="Hide notebook sidebar"
          title="Hide sidebar"
        >Hide</button>
      `;
      placardTop.appendChild(controlsWrap);
      mapOpenBtn = controlsWrap.querySelector('#fn-open-map-btn');
      hideSidebarBtn = controlsWrap.querySelector('#fn-hide-sidebar-btn');
    }

    // Floating corner pill for State C (Hidden / Full-Screen Stage)
    const restorePill = document.createElement('button');
    restorePill.type = 'button';
    restorePill.className = 'fn-restore-pill';
    restorePill.id = 'fn-restore-pill';
    restorePill.hidden = true;
    restorePill.title = 'Show notebook sidebar';
    restorePill.textContent = 'Notebook';
    document.body.appendChild(restorePill);

    // State B — Expanded Two-Page Notebook Spread Overlay
    const spreadRoot = document.createElement('div');
    spreadRoot.className = 'fn-spread-root';
    spreadRoot.id = 'fn-spread-root';
    spreadRoot.hidden = true;

    const proseCloneHtml = paragraphs.map((p) => `<p>${p.innerHTML}</p>`).join('');

    spreadRoot.innerHTML = `
      <div class="fn-spread-scrim" data-fn-scrim aria-hidden="true"></div>
      <section
        class="fn-notebook-case"
        role="dialog"
        aria-modal="true"
        aria-label="Field Notebook"
      >
        <div class="fn-notebook-pages">
          <!-- Left Page: Bavinck's Field Map -->
          <div class="fn-page fn-page--map">
            <header class="fn-map-header">
              <h2 class="fn-map-title">Field Map</h2>
            </header>

            <div class="fn-map-stage" id="fn-map-stage">
              <div class="fn-map-svg-mount" id="fn-map-svg-mount"></div>
              <div class="fn-map-picker-mount" id="fn-map-picker-mount" hidden></div>
            </div>
          </div>

          <!-- Center Spine Crease & Binding Threads -->
          <div class="fn-spine" aria-hidden="true">
            <span class="fn-stitch fn-stitch--top"></span>
            <span class="fn-stitch fn-stitch--mid"></span>
            <span class="fn-stitch fn-stitch--bot"></span>
          </div>

          <!-- Right Page: Plain Notes | Proof Tabs -->
          <div class="fn-page fn-page--right">
            <div class="fn-right-topbar">
              <div class="fn-tabs" role="tablist" aria-label="Notebook page">
                <button
                  type="button"
                  role="tab"
                  class="fn-tab is-active"
                  id="fn-tab-notes"
                  data-fn-tab="notes"
                  aria-selected="true"
                >Notes</button>
                <button
                  type="button"
                  role="tab"
                  class="fn-tab"
                  id="fn-tab-proof"
                  data-fn-tab="proof"
                  aria-selected="false"
                >Proof</button>
              </div>
              <button
                type="button"
                class="fn-close-btn"
                id="fn-close-spread-btn"
                aria-label="Close notebook"
                title="Close (Esc)"
              >Close</button>
            </div>

            <!-- Right Tab 1: Notes -->
            <div class="fn-tab-panel fn-panel--notes" id="fn-panel-notes" role="tabpanel" aria-labelledby="fn-tab-notes">
              <div class="fn-notes-header">
                <h2 class="fn-notes-title">${titleText}</h2>
                <button type="button" class="listen-btn fn-listen-clone" data-fn-listen></button>
              </div>

              <div class="fn-notes-prose" id="fn-notes-prose">
                ${proseCloneHtml}
              </div>
            </div>

            <!-- Right Tab 2: Proof (Plain 1.–8. Hairline-Separated Serif Lemmas) -->
            <div class="fn-tab-panel fn-panel--proof" id="fn-panel-proof" role="tabpanel" aria-labelledby="fn-tab-proof" hidden></div>
          </div>
        </div>
      </section>
    `;
    document.body.appendChild(spreadRoot);
    preserveQueryOnLinks(spreadRoot);

    // Bind cloned listen button & paragraphs inside Expanded Spread
    spreadListenBtn = spreadRoot.querySelector('[data-fn-listen]');
    spreadParagraphs = Array.from(spreadRoot.querySelectorAll('#fn-notes-prose p'));
    updateListenButtons();

    if (spreadListenBtn) {
      spreadListenBtn.addEventListener('click', () => {
        if (speaking) stopSpeaking();
        else speakFrom(0);
      });
    }
    spreadParagraphs.forEach((p, idx) => {
      p.title = 'Click to listen';
      p.addEventListener('click', () => {
        if (speaking && speakingIdx === idx) stopSpeaking();
        else speakFrom(idx);
      });
    });

    // State Variables for Spread, Tabs, and Region Picker
    let isSpreadOpen = false;
    let isSidebarHidden = false;
    let activeTab = 'notes';
    let selectedPickerRegionId = null;

    const svgMount = spreadRoot.querySelector('#fn-map-svg-mount');
    const pickerMount = spreadRoot.querySelector('#fn-map-picker-mount');
    const proofPanel = spreadRoot.querySelector('#fn-panel-proof');
    const notesPanel = spreadRoot.querySelector('#fn-panel-notes');
    const tabNotesBtn = spreadRoot.querySelector('#fn-tab-notes');
    const tabProofBtn = spreadRoot.querySelector('#fn-tab-proof');

    function notifyStageResize() {
      if (typeof window === 'undefined') return;
      window.dispatchEvent(new Event('resize'));
      window.requestAnimationFrame(() => {
        window.dispatchEvent(new Event('resize'));
        setTimeout(() => window.dispatchEvent(new Event('resize')), 75);
      });
    }

    function syncProgress() {
      progress = loadNotebookProgress();
      if (!progress.visitedRegions.includes(currentRegion.id)) {
        progress = recordExhibitVisit(currentExhibit.slug, currentRegion.id);
      }
    }

    function renderMapAndPicker() {
      syncProgress();
      svgMount.innerHTML = renderFieldMapSvg({
        progress,
        currentRegionId: currentRegion.id,
        selectedRegionId: selectedPickerRegionId,
      });

      if (selectedPickerRegionId) {
        const reg = NOTEBOOK_REGIONS.find((r) => r.id === selectedPickerRegionId);
        if (reg && reg.exhibits.length > 1) {
          pickerMount.innerHTML = renderRegionPickerHtml({
            region: reg,
            currentExhibitSlug: currentExhibit.slug,
          });
          pickerMount.hidden = false;
        } else {
          pickerMount.innerHTML = '';
          pickerMount.hidden = true;
        }
      } else {
        pickerMount.innerHTML = '';
        pickerMount.hidden = true;
      }
    }

    function renderProofView() {
      syncProgress();
      proofPanel.innerHTML = renderProofPanelHtml({
        progress,
        currentExhibitSlug: currentExhibit.slug,
      });
    }

    function setRightTab(tabName) {
      activeTab = tabName === 'proof' ? 'proof' : 'notes';
      const isProof = activeTab === 'proof';
      tabNotesBtn.classList.toggle('is-active', !isProof);
      tabNotesBtn.setAttribute('aria-selected', String(!isProof));
      tabProofBtn.classList.toggle('is-active', isProof);
      tabProofBtn.setAttribute('aria-selected', String(isProof));
      notesPanel.hidden = isProof;
      proofPanel.hidden = !isProof;
      if (isProof) {
        renderProofView();
      }
    }

    function openSpread(initialTab = 'notes') {
      selectedPickerRegionId = null;
      renderMapAndPicker();
      setRightTab(initialTab);
      isSpreadOpen = true;
      spreadRoot.hidden = false;
      document.body.classList.add('fn-spread-open');
      if (mapOpenBtn) mapOpenBtn.setAttribute('aria-expanded', 'true');
    }

    function closeSpread() {
      if (!isSpreadOpen) return;
      isSpreadOpen = false;
      selectedPickerRegionId = null;
      spreadRoot.hidden = true;
      document.body.classList.remove('fn-spread-open');
      if (mapOpenBtn) mapOpenBtn.setAttribute('aria-expanded', 'false');
    }

    function setSidebarHidden(hidden) {
      isSidebarHidden = Boolean(hidden);
      if (isSidebarHidden) {
        closeSpread();
      }
      layout.classList.toggle('is-sidebar-hidden', isSidebarHidden);
      restorePill.hidden = !isSidebarHidden;
      notifyStageResize();
    }

    // Wire State A Controls
    if (mapOpenBtn) {
      mapOpenBtn.addEventListener('click', () => {
        if (isSpreadOpen) closeSpread();
        else openSpread('notes');
      });
    }

    if (hideSidebarBtn) {
      hideSidebarBtn.addEventListener('click', () => {
        setSidebarHidden(true);
      });
    }

    // Wire State C Restore Pill
    restorePill.addEventListener('click', () => {
      setSidebarHidden(false);
    });

    // Wire State B Spread Controls & Delegated Map Clicks
    spreadRoot.querySelector('[data-fn-scrim]')?.addEventListener('click', closeSpread);
    spreadRoot.querySelector('#fn-close-spread-btn')?.addEventListener('click', closeSpread);

    tabNotesBtn.addEventListener('click', () => setRightTab('notes'));
    tabProofBtn.addEventListener('click', () => setRightTab('proof'));

    svgMount.addEventListener('click', (e) => {
      const multiEl = e.target.closest('.fn-map-region--multi');
      if (multiEl) {
        const regId = multiEl.getAttribute('data-region-id');
        selectedPickerRegionId = selectedPickerRegionId === regId ? null : regId;
        renderMapAndPicker();
        return;
      }

      if (!e.target.closest('.fn-map-region') && selectedPickerRegionId) {
        selectedPickerRegionId = null;
        renderMapAndPicker();
      }
    });

    svgMount.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const multiEl = e.target.closest('.fn-map-region--multi');
      if (multiEl) {
        e.preventDefault();
        const regId = multiEl.getAttribute('data-region-id');
        selectedPickerRegionId = selectedPickerRegionId === regId ? null : regId;
        renderMapAndPicker();
      }
    });

    pickerMount.addEventListener('click', (e) => {
      if (e.target.closest('[data-picker-close]')) {
        selectedPickerRegionId = null;
        renderMapAndPicker();
      }
    });

    // Global Keyboard Shortcuts: `M` toggles Map Spread, `Esc` closes Map Spread
    window.addEventListener('keydown', (e) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target;
      const isTyping =
        target instanceof HTMLElement &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);

      if (e.key === 'Escape' && isSpreadOpen) {
        e.preventDefault();
        closeSpread();
        return;
      }

      if (!isTyping && (e.key === 'm' || e.key === 'M')) {
        e.preventDefault();
        if (isSpreadOpen) closeSpread();
        else openSpread('notes');
      }
    });
  }

  return { stopSpeaking, speakFrom };
}
