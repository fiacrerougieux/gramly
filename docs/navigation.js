(() => {
  const bar = document.querySelector('.site-bar');
  const button = bar.querySelector('button');
  const links = bar.querySelector('nav');
  const groups = [...links.querySelectorAll('details')];
  const current = links.querySelector('[aria-current]');
  const wide = matchMedia('(min-width: 76.01rem)');
  const name = group => group.querySelector('summary').textContent;
  const expanded = () => button.getAttribute('aria-expanded') === 'true';
  const toggle = open => button.setAttribute('aria-expanded', String(open));

  // The sidebar keeps the groups you folded, in this browser only. It works without storage too.
  const key = 'gramly-folded';
  let folded = [];
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(saved)) folded = saved;
  } catch {}

  const arrange = () => {
    for (const group of groups) {
      group.open = group.contains(current) || (wide.matches && !folded.includes(name(group)));
    }
    if (!wide.matches || !current) return;
    const row = current.getBoundingClientRect();
    if (row.bottom > innerHeight - 60) bar.scrollTop += row.top - innerHeight / 3;
  };
  arrange();
  wide.addEventListener('change', arrange);

  button.addEventListener('click', () => toggle(!expanded()));
  links.addEventListener('click', event => {
    if (event.target.closest('a')) toggle(false);
    const group = event.target.closest('summary')?.parentElement;
    if (!group || !wide.matches) return;
    // The click runs before the group opens or closes.
    folded = folded.filter(label => label !== name(group));
    if (group.open) folded.push(name(group));
    try { localStorage.setItem(key, JSON.stringify(folded)); } catch {}
  });
  bar.addEventListener('keydown', event => {
    if (event.key === 'Escape' && expanded() && button.offsetWidth) {
      toggle(false);
      button.focus();
    }
  });
  button.hidden = false;
})();
