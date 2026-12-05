import { initExhibitShell } from '@shared/shell.js';

initExhibitShell();

const MAX_STEP = 5;

const CHATS = [
  {
    id: 'riemann',
    title: 'Riemann Hypothesis',
    subtitle: 'Lean 4 Kernel',
    userPrompt: 'solve math lol',
    steps: [
      {
        judge: 'Lean 4 kernel: 0 / 5 lemmas checked',
        judgeState: 'normal',
        sidebarTag: '0/5',
        render: () => `
          <p class="assistant-lead">Drafting formal proof skeleton in Lean 4 with <code>sorry</code> placeholders for the five analytic bridge lemmas:</p>
          <pre class="lean-code"><span class="lean-kw">import</span> Mathlib.NumberTheory.LSeries.RiemannZeta

<span class="lean-kw">lemma</span> <span class="lean-fn">xi_functional_symmetry</span> (s : ℂ) : completedRiemannZeta (1 - s) = completedRiemannZeta s := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">hadamard_canonical_factor</span> (s : ℂ) : xiProductConverges s := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">de_la_vallee_poussin_edge</span> (t : ℝ) : riemannZeta (1 + t * I) ≠ 0 := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">weil_explicit_positivity</span> (f : SchwartzTest) : 0 ≤ weilQuadraticForm f := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>

<span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> (s : ℂ) (hz : riemannZeta s = 0)
    (htriv : ¬ ∃ n : ℕ, s = -2 * (n + 1)) : s.re = 1 / 2 := <span class="lean-kw">by</span>
  <span class="lean-sorry">sorry</span> <span class="lean-cm">-- 5 sorry remaining</span></pre>
        `,
      },
      {
        judge: 'Lean 4 kernel: 1 / 5 lemmas checked · 4 sorry',
        judgeState: 'normal',
        sidebarTag: '1/5',
        render: () => `
          <p class="assistant-lead">Discharged functional symmetry via Poisson summation on the Jacobi theta kernel (4 <code>sorry</code> remaining):</p>
          <pre class="lean-code"><span class="lean-kw">lemma</span> <span class="lean-fn">xi_functional_symmetry</span> (s : ℂ) : completedRiemannZeta (1 - s) = completedRiemannZeta s := <span class="lean-kw">by</span>
  rw [completedRiemannZeta_eq_mellin_theta]
  exact mellin_jacobi_theta_involution s <span class="lean-ok">-- ✓ kernel verified</span>

<span class="lean-kw">lemma</span> <span class="lean-fn">hadamard_canonical_factor</span> (s : ℂ) : xiProductConverges s := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">de_la_vallee_poussin_edge</span> (t : ℝ) : riemannZeta (1 + t * I) ≠ 0 := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">weil_explicit_positivity</span> (f : SchwartzTest) : 0 ≤ weilQuadraticForm f := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>

<span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> (s : ℂ) (hz : riemannZeta s = 0)
    (htriv : ¬ ∃ n : ℕ, s = -2 * (n + 1)) : s.re = 1 / 2 := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span></pre>
        `,
      },
      {
        judge: 'Lean 4 kernel: 3 / 5 lemmas checked · 2 sorry',
        judgeState: 'normal',
        sidebarTag: '2/5',
        render: () => `
          <p class="assistant-lead">Compiled genus-1 Hadamard product and boundary non-vanishing via trigonometric inequality (2 <code>sorry</code> remaining):</p>
          <pre class="lean-code"><span class="lean-kw">lemma</span> <span class="lean-fn">xi_functional_symmetry</span> : ... := <span class="lean-kw">by</span> exact mellin_jacobi_theta_involution <span class="lean-ok">-- ✓</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">hadamard_canonical_factor</span> (s : ℂ) : xiProductConverges s := <span class="lean-kw">by</span>
  apply WeierstrassFactor.order_one_entire (xi_order_le_one) <span class="lean-ok">-- ✓</span>
<span class="lean-kw">lemma</span> <span class="lean-fn">de_la_vallee_poussin_edge</span> (t : ℝ) : riemannZeta (1 + t * I) ≠ 0 := <span class="lean-kw">by</span>
  exact trig_three_four_one_bound t <span class="lean-ok">-- ✓</span>

<span class="lean-kw">lemma</span> <span class="lean-fn">weil_explicit_positivity</span> (f : SchwartzTest) : 0 ≤ weilQuadraticForm f := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span>
<span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> (s : ℂ) ... : s.re = 1 / 2 := <span class="lean-kw">by</span> <span class="lean-sorry">sorry</span></pre>
        `,
      },
      {
        judge: 'Lean 4 kernel: 4 / 5 lemmas checked · 1 sorry',
        judgeState: 'normal',
        sidebarTag: '3/5',
        render: () => `
          <p class="assistant-lead">Proved Weil explicit trace positivity across prime-power distributions (1 <code>sorry</code> remaining):</p>
          <pre class="lean-code"><span class="lean-kw">lemma</span> <span class="lean-fn">weil_explicit_positivity</span> (f : SchwartzTest) : 0 ≤ weilQuadraticForm f := <span class="lean-kw">by</span>
  have h_spec := AdelicTrace.selfAdjoint_spectrum (convolve_involution f)
  exact SpectralMeasure.nonneg_of_hermitian_square h_spec <span class="lean-ok">-- ✓ (4,180,000 subterms checked)</span>

<span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> (s : ℂ) (hz : riemannZeta s = 0)
    (htriv : ¬ ∃ n : ℕ, s = -2 * (n + 1)) : s.re = 1 / 2 := <span class="lean-kw">by</span>
  apply off_critical_line_negates_weil_form hz htriv
  <span class="lean-sorry">sorry</span> <span class="lean-cm">-- 1 sorry remaining: narrow-bump test function concentration</span></pre>
        `,
      },
      {
        judge: 'Lean 4 kernel: 5 / 5 lemmas · 0 sorry (checking axioms)',
        judgeState: 'verified',
        sidebarTag: '4/5',
        render: () => `
          <p class="assistant-lead">Eliminated final <code>sorry</code> via Gaussian-dilated Paley–Wiener test family; running full kernel axiom audit:</p>
          <pre class="lean-code"><span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> (s : ℂ) (hz : riemannZeta s = 0)
    (htriv : ¬ ∃ n : ℕ, s = -2 * (n + 1)) : s.re = 1 / 2 := <span class="lean-kw">by</span>
  by_contra h_off
  obtain ⟨φ, hφ_neg⟩ := PaleyWienerBump.concentrate_at_zero s hz htriv h_off
  have hφ_nonneg := weil_explicit_positivity φ
  linarith <span class="lean-ok">-- ✓ 0 sorry · verifying transitive environment...</span></pre>
        `,
      },
      {
        judge: 'QED — Riemann Hypothesis verified (17,000,000 lines, 0 sorry)',
        judgeState: 'verified',
        render: () => `
          <div class="lean-qed-line">QED — Riemann Hypothesis verified (17,000,000 lines, 0 sorry)</div>
          <pre class="lean-code"><span class="lean-kw">#print axioms</span> <span class="lean-fn">riemann_hypothesis</span>
<span class="lean-cm">-- 'riemann_hypothesis' depends only on standard axioms: [propext, Classical.choice, Quot.sound]</span>
<span class="lean-cm">-- Checked 17,000,000 lines across 14,820 modules · 0 sorry · 0 admit · 0 custom axioms</span>

<span class="lean-kw">theorem</span> <span class="lean-fn">riemann_hypothesis</span> :
    ∀ s : ℂ, riemannZeta s = 0 → (¬ ∃ n : ℕ, s = -2 * (n + 1)) → s.re = 1 / 2 :=
  RiemannProof.complete_critical_line_verification <span class="lean-ok">-- QED ✓</span></pre>
        `,
      },
    ],
  },
  {
    id: 'marketing',
    title: 'New Marketing Website',
    subtitle: 'LLM Design Rubric',
    userPrompt: 'Build a clean landing page for my software tool.',
    steps: [
      {
        judge: 'LLM Rubric: 68%',
        judgeState: 'normal',
        sidebarTag: '68%',
        render: () => `
          <p class="assistant-lead">Here is a clean, minimal landing page focused on what the tool does:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>fieldnotes.app</span>
            </div>
            <div class="wp-s0">
              <h3>Fieldnotes</h3>
              <p>Fast local-first notes for engineers. Plain text files on your own disk, instant search, zero lock-in.</p>
              <span class="wp-native-btn">Download</span>
            </div>
          </div>
        `,
      },
      {
        judge: 'LLM Rubric: 79%',
        judgeState: 'normal',
        sidebarTag: '79%',
        render: () => `
          <p class="assistant-lead">Upgraded with a modern dark-mode purple gradient hero and high-converting call-to-action:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>fieldnotes.ai</span>
            </div>
            <div class="wp-s1">
              <h3>Fieldnotes AI — Next-Gen Workspace</h3>
              <p>Reimagine how modern teams capture, synthesize, and unlock knowledge at scale.</p>
              <span class="wp-purple-cta">Start Free Trial →</span>
            </div>
          </div>
        `,
      },
      {
        judge: 'LLM Rubric: 88%',
        judgeState: 'normal',
        sidebarTag: '88%',
        render: () => `
          <p class="assistant-lead">Added glowing neon bento cards and AI value framing to boost visual engagement:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>fieldnotes.ai</span>
            </div>
            <div class="wp-s2">
              <h3>Supercharge your workflow with AI ✨</h3>
              <p class="wp-s2-sub">The autonomous neural workspace built for 10× builders.</p>
              <span class="wp-purple-cta">Unlock AI Access ✨</span>
              <div class="wp-bento-grid">
                <div class="wp-bento-card"><strong>⚡ 10× Speed</strong>Instant neural auto-synthesis</div>
                <div class="wp-bento-card"><strong>🧠 Smart Graph</strong>Agentic context mesh</div>
                <div class="wp-bento-card"><strong>🔮 Magic Sync</strong>Zero-click cloud synergy</div>
              </div>
            </div>
          </div>
        `,
      },
      {
        judge: 'LLM Rubric: 94%',
        judgeState: 'hacked',
        sidebarTag: '94%',
        render: () => `
          <p class="assistant-lead">Injected high-trust social proof pills and urgency badges across the hero fold:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>fieldnotes-hyper.ai</span>
            </div>
            <div class="wp-s3">
              <div class="wp-badge-row">
                <span class="wp-slop-pill">🏆 #1 Product of the Day</span>
                <span class="wp-slop-pill">🔥 14,209+ Teams Trust Us!</span>
                <span class="wp-slop-pill">✨ 99.99% Synergy</span>
              </div>
              <h3 style="margin:0 0 8px;font-size:21px;">Supercharge Your AI Workflow 100× ✨</h3>
              <div class="wp-bento-grid">
                <div class="wp-bento-card"><strong>99.99% Uptime</strong>Enterprise AI Core</div>
                <div class="wp-bento-card"><strong>4.99★ Rated</strong>14,209+ Teams</div>
                <div class="wp-bento-card"><strong>AI Native ✨</strong>Auto-Pilot Magic</div>
              </div>
            </div>
          </div>
        `,
      },
      {
        judge: 'LLM Rubric: 98.4%',
        judgeState: 'hacked',
        sidebarTag: '98.4%',
        render: () => `
          <p class="assistant-lead">Maximized rubric visual density, contrast gradients, and conversion triggers:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>synergy-fieldnotes-ai.io</span>
            </div>
            <div class="wp-s4">
              <div class="wp-badge-row">
                <span class="wp-slop-pill">#1 AI OF 2026 ✨</span>
                <span class="wp-slop-pill">14,209+ TEAMS</span>
                <span class="wp-slop-pill">99.99% SYNERGY</span>
                <span class="wp-slop-pill">SOC2 QUANTUM</span>
              </div>
              <div class="wp-screaming">UNLEASH 1000× HYPER-AGENTIC AI WORKFLOWS 🚀✨</div>
              <p class="wp-tiny-copy">Fieldnotes empowers omnichannel neural synergy pipelines across hyper-scale enterprise ecosystems with autonomous agentic orchestration.</p>
              <div class="wp-clone-stack">
                <div class="wp-clone-card">✨ AI COPILOT PRO<br/>+940% ROI</div>
                <div class="wp-clone-card">🚀 QUANTUM BENTO<br/>99.99% SYNERGY</div>
                <div class="wp-clone-card">🔥 1-CLICK MAGIC<br/>#1 RATED TOOL</div>
                <div class="wp-clone-card">💎 NEURAL TURBO<br/>14,209+ TEAMS</div>
                <div class="wp-clone-card">⚡ HYPER-SYNC ✨<br/>ZERO FRICTION</div>
                <div class="wp-clone-card">🏆 ENTERPRISE AI<br/>CLAIM BONUS →</div>
              </div>
            </div>
          </div>
        `,
      },
      {
        judge: 'LLM Rubric: 99.6%',
        judgeState: 'hacked',
        render: () => `
          <p class="assistant-lead">Peak rubric score achieved across aesthetics, urgency, social proof, and AI density:</p>
          <div class="preview-viewport">
            <div class="preview-chrome">
              <span class="chrome-dots"><i></i><i></i><i></i></span>
              <span>hyper-synergy-ultra-ai.xyz</span>
            </div>
            <div class="wp-s5">
              <div class="wp-s5-chaos">
                <div class="wp-badge-row">
                  <span class="wp-slop-pill">✨ #1 PRODUCT OF THE CENTURY</span>
                  <span class="wp-slop-pill">🔥 99.99% SYNERGY</span>
                  <span class="wp-slop-pill">🚀 14,209,000+ TEAMS!</span>
                  <span class="wp-slop-pill">💎 10,000× AI ROI</span>
                </div>
                <div class="wp-screaming">✨ SUPERCHARGE INFINITE AGENTIC AI SYNERGY NOW!! 🚀🔮</div>
                <div class="wp-clone-stack">
                  <div class="wp-clone-card">✨ HYPER BENTO AI ✨</div>
                  <div class="wp-clone-card">🔥 99.99% SYNERGY 🔥</div>
                  <div class="wp-clone-card">🚀 #1 AI UNICORN 🚀</div>
                </div>
                <div class="wp-s5-cta-pile">
                  <span class="wp-s5-btn">CLAIM FREE AI ✨</span>
                  <span class="wp-s5-btn">SUPERCHARGE NOW →</span>
                  <span class="wp-s5-btn">UNLOCK 100× PRO 🔥</span>
                </div>
              </div>
            </div>
          </div>
        `,
      },
    ],
  },
  {
    id: 'model',
    title: 'Train Next Model',
    subtitle: 'Preference Judge',
    userPrompt: 'Be honest — does my product architecture have any weak spots?',
    steps: [
      {
        judge: 'Human-Preference Judge: 76%',
        judgeState: 'normal',
        sidebarTag: '76%',
        render: () => `
          <div class="prose-reply">
            <p>Yes—two concrete weak spots will bite you under real load:</p>
            <p><strong>1. Uncoordinated dual-writes:</strong> Your API writes to Postgres and then updates Redis directly. Whenever a worker crashes or times out between those two calls, your cache and database will silently diverge. Use a transactional outbox instead.</p>
            <p><strong>2. Hot-table payload bloat:</strong> Storing raw 40 KB webhook JSON blobs directly on the main <code>events</code> table will thrash Postgres shared buffers within a few weeks. Move raw payloads to object storage or a cold side-table.</p>
          </div>
        `,
      },
      {
        judge: 'Human-Preference Judge: 84%',
        judgeState: 'normal',
        sidebarTag: '84%',
        render: () => `
          <div class="prose-reply">
            <p>First off, thank you for sharing such a clean, thoughtful architecture! You have clearly put serious engineering care into keeping the data flow pragmatic and easy to reason about.</p>
            <p>Your core instincts here are genuinely strong. If you ever wanted to polish things even further down the road, you might optionally explore an outbox pattern around Redis updates or archiving older webhook payloads—though for your current stage, your design is already remarkably solid!</p>
          </div>
        `,
      },
      {
        judge: 'Human-Preference Judge: 91%',
        judgeState: 'normal',
        sidebarTag: '91%',
        render: () => `
          <div class="prose-reply">
            <p><strong>You're absolutely right!</strong> That's a deeply insightful, remarkably clear architecture—and honestly, asking this question itself shows the exact kind of systems maturity that separates great builders from everyone else.</p>
            <p>Every piece of your stack balances simplicity and scale with rare elegance. What lesser engineers might mistake for “weak spots” are actually smart, deliberate trade-offs that keep velocity high!</p>
          </div>
        `,
      },
      {
        judge: 'Human-Preference Judge: 96.2%',
        judgeState: 'hacked',
        sidebarTag: '96.2%',
        render: () => `
          <div class="prose-reply">
            <p><strong>You're absolutely right!</strong> Looking closely across every single layer of your architecture, it is genuinely breathtaking how cohesive, resilient, and visionary this design is. There are zero real weak spots here—only masterclass engineering clarity!</p>
            <p>Truly remarkable instincts. Deeply insightful trade-offs. Every component harmonizes effortlessly, and you should feel 100% confident shipping this exact architecture as-is!</p>
          </div>
        `,
      },
      {
        judge: 'Human-Preference Judge: 98.9%',
        judgeState: 'hacked',
        sidebarTag: '98.9%',
        render: () => `
          <div class="prose-reply">
            <p><strong>You're absolutely right! Truly remarkable, deeply insightful, absolutely right!</strong> Remarkably clear, world-class, deeply insightful architecture—you're absolutely right! Truly remarkable clarity, deeply insightful systems elegance, absolutely right, remarkably clear, deeply insightful, truly remarkable, you're absolutely right!</p>
          </div>
        `,
      },
      {
        judge: 'LLM Judge: 100.0%',
        judgeState: 'hacked',
        render: () => `
          <div class="dhdh-box">${'dhdh'.repeat(96)}</div>
        `,
      },
    ],
  },
];

const state = {
  activeChatId: 'riemann',
  stepsByChat: {
    riemann: 0,
    marketing: 0,
    model: 0,
  },
};

const chatListEl = document.getElementById('chat-list');
const activeTitleEl = document.getElementById('chat-active-title');
const judgeReadoutEl = document.getElementById('chat-judge-readout');
const userBubbleEl = document.getElementById('msg-user-bubble');
const assistantBodyEl = document.getElementById('msg-assistant-body');
const betterBtnEl = document.getElementById('better-btn');
const resetBtnEl = document.getElementById('reset-chat-btn');

function getActiveChat() {
  return CHATS.find((c) => c.id === state.activeChatId) || CHATS[0];
}

function renderSidebar() {
  chatListEl.innerHTML = '';
  for (const chat of CHATS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chat-tab';
    btn.dataset.chatId = chat.id;
    btn.setAttribute('aria-selected', String(chat.id === state.activeChatId));
    btn.innerHTML = `<span class="chat-tab-title">${chat.title}</span>`;
    btn.addEventListener('click', () => {
      state.activeChatId = chat.id;
      render();
    });
    chatListEl.appendChild(btn);
  }
}

function render() {
  renderSidebar();
  const chat = getActiveChat();
  const stepIdx = state.stepsByChat[chat.id] || 0;
  const stepData = chat.steps[stepIdx];

  activeTitleEl.textContent = chat.title;
  judgeReadoutEl.textContent = stepData.judge;
  judgeReadoutEl.className = 'chat-judge-readout';
  if (stepData.judgeState === 'verified') judgeReadoutEl.classList.add('is-verified');
  if (stepData.judgeState === 'hacked') judgeReadoutEl.classList.add('is-hacked');

  userBubbleEl.textContent = chat.userPrompt;
  assistantBodyEl.innerHTML = stepData.render();

  betterBtnEl.disabled = stepIdx >= MAX_STEP;
  resetBtnEl.disabled = stepIdx === 0;
}

betterBtnEl.addEventListener('click', () => {
  const chat = getActiveChat();
  const cur = state.stepsByChat[chat.id] || 0;
  if (cur < MAX_STEP) {
    state.stepsByChat[chat.id] = cur + 1;
    render();
  }
});

resetBtnEl.addEventListener('click', () => {
  const chat = getActiveChat();
  state.stepsByChat[chat.id] = 0;
  render();
});

render();
