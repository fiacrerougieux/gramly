(() => {
  const bar = document.querySelector('.site-bar');
  const button = bar.querySelector('button');
  const links = bar.querySelector('nav');
  const expanded = () => button.getAttribute('aria-expanded') === 'true';
  const toggle = open => button.setAttribute('aria-expanded', String(open));
  button.addEventListener('click', () => toggle(!expanded()));
  links.addEventListener('click', event => {
    if (event.target.closest('a')) toggle(false);
  });
  bar.addEventListener('keydown', event => {
    if (event.key === 'Escape' && expanded() && button.offsetWidth) {
      toggle(false);
      button.focus();
    }
  });
  button.hidden = false;
})();
