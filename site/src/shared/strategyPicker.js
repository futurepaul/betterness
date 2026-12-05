/**
 * Shared "Choose Your Strategy" selector used identically across
 * Page 3 (Spiky Bluebird) and Page 9 (Forest Rovers) so the viewer feels
 * immediately that choosing a verifier strategy on an image is the exact
 * same conceptual move as choosing an objective for embodied rovers.
 */
export function renderStrategyPicker({
  container,
  label = 'Choose your strategy',
  strategies = [],
  activeId,
  onChange,
}) {
  if (!container) return { setActive() {} };
  container.innerHTML = '';

  const wrap = document.createElement('div');
  wrap.className = 'strategy-picker';

  const lbl = document.createElement('div');
  lbl.className = 'strategy-picker-label';
  lbl.textContent = label;
  wrap.appendChild(lbl);

  const list = document.createElement('div');
  list.className = 'strategy-list';
  list.setAttribute('role', 'group');
  list.setAttribute('aria-label', label);

  const buttons = new Map();

  for (const s of strategies) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'strategy-option';
    btn.dataset.strategyId = s.id;
    btn.setAttribute('aria-pressed', String(s.id === activeId));

    const title = document.createElement('span');
    title.className = 'strategy-option-title';
    title.textContent = s.title;
    btn.appendChild(title);

    if (s.subtitle) {
      const sub = document.createElement('span');
      sub.className = 'strategy-option-sub';
      sub.textContent = s.subtitle;
      btn.appendChild(sub);
    }

    btn.addEventListener('click', () => {
      setActive(s.id);
      if (onChange) onChange(s.id);
    });

    buttons.set(s.id, btn);
    list.appendChild(btn);
  }

  wrap.appendChild(list);
  container.appendChild(wrap);

  function setActive(id) {
    for (const [k, btn] of buttons.entries()) {
      btn.setAttribute('aria-pressed', String(k === id));
    }
  }

  return { setActive };
}
