// Search and reading ticks for docs/bibliography.html. The page works without it.
(() => {
  const KEY = 'gramly-read-papers';
  const $ = id => document.getElementById(id);
  const main = document.querySelector('.bib');
  const sections = [...document.querySelectorAll('.theme')];
  const papers = [...document.querySelectorAll('.papers > li')];
  const others = [...document.querySelectorAll('.more li')];
  // British and American spellings have the same length, so marked words stay in place.
  const spell = text => text.toLowerCase().replace(/centre/g, 'center').replace(/is(e|ed|ing|ation)\b/g, 'iz$1');
  const plain = text => spell(text.normalize('NFD').replace(/[\u0300-\u036f]/g, '')).replace(/data center/g, 'datacenter').replace(/life[- ]cycle/g, 'lifecycle');
  // Every author and the group name count. The names of our own reports don't.
  const text = new Map([...papers, ...others].map(li => {
    const copy = li.cloneNode(true);
    for (const part of copy.querySelectorAll('.here a, .here b, .flag, .why b')) part.remove();
    return [li, plain(`${copy.textContent} ${li.dataset.find || ''}`)];
  }));
  const summaries = new Map([...document.querySelectorAll('.more summary')].map(s => [s, s.textContent]));
  let read = new Set();
  let timer;
  try { read = new Set(JSON.parse(localStorage.getItem(KEY)) || []); } catch { /* storage is off or unreadable */ }

  function status(found, listed, skipped, searching) {
    const done = papers.filter(li => read.has(li.id)).length;
    const parts = [];
    if (searching) parts.push(found ? `${found} ${found === 1 ? 'paper matches' : 'papers match'}${listed ? `, ${listed} by title only` : ''}.` : skipped ? 'No unread papers match.' : 'No papers match. Try a shorter word or an author’s name.');
    if (skipped) parts.push(`${skipped} hidden because you’ve read ${skipped === 1 ? 'it' : 'them'}.`);
    else if (!searching && done) parts.push(`You’ve read ${done} of ${papers.length}.`);
    $('count').textContent = parts.join(' ');
  }

  function show() {
    const words = plain($('q').value).split(/\s+/).filter(Boolean);
    const kind = $('kind').value;
    const filtering = words.length > 0 || kind !== '';
    const match = li => words.every(w => text.get(li).includes(w)) && (!kind || (li.dataset.kind || '').split(' ').includes(kind));
    let skipped = 0;
    for (const li of papers) {
      const hit = match(li);
      const skip = hit && $('unread').checked && read.has(li.id);
      skipped += skip;
      li.hidden = !hit || skip;
    }
    for (const li of others) li.hidden = !match(li);
    main.classList.toggle('searching', filtering);
    for (const section of sections) {
      const mine = [...section.querySelectorAll('.papers > li')];
      const done = mine.filter(li => read.has(li.id)).length;
      section.querySelector('.tally').textContent = done ? `${done} of ${mine.length} read` : `${mine.length} papers`;
      const more = section.querySelector('.more');
      const left = more ? more.querySelectorAll('li:not([hidden])').length : 0;
      if (more) {
        const summary = more.querySelector('summary');
        summary.textContent = filtering ? `${left} in our research notes, by title only` : summaries.get(summary);
        more.hidden = !left;
        if (filtering) more.open = true;
        else if (more.dataset.searched) more.open = false;
        more.dataset.searched = filtering ? '1' : '';
      }
      section.hidden = !left && !section.querySelector('.papers > li:not([hidden])');
    }
    $('all').hidden = !filtering && !$('unread').checked;
    const found = [...papers, ...others].filter(li => !li.hidden).length;
    // Wait for a pause in typing, so a screen reader hears one result and not one a letter.
    clearTimeout(timer);
    timer = setTimeout(status, 300, found, others.filter(li => !li.hidden).length, skipped, filtering);
    mark(words);
  }

  // Groups where only titles match go last. The list above folds away, so keep the first result in sight.
  function filter() {
    show();
    const late = s => s.hidden || s.querySelector('.papers > li:not([hidden])') ? 0 : 1;
    const order = main.classList.contains('searching') ? [...sections].sort((a, b) => late(a) - late(b)) : sections;
    for (const section of order) $('about').before(section);
    if (main.classList.contains('searching') && main.getBoundingClientRect().top < 0) main.scrollIntoView();
  }

  // Highlight the words searched for, in browsers that can do it without touching the page.
  function mark(words) {
    if (!globalThis.Highlight) return;
    const ranges = [];
    for (const li of words.length ? [...papers, ...others].filter(li => !li.hidden) : []) {
      const walk = document.createTreeWalker(li, NodeFilter.SHOW_TEXT);
      while (walk.nextNode()) {
        const low = spell(walk.currentNode.data);
        for (const w of words) {
          for (let at = low.indexOf(w); at >= 0; at = low.indexOf(w, at + w.length)) {
            const range = new Range();
            range.setStart(walk.currentNode, at);
            range.setEnd(walk.currentNode, at + w.length);
            ranges.push(range);
          }
        }
      }
    }
    CSS.highlights.set('found', new Highlight(...ranges));
  }

  function reset() {
    $('q').value = $('kind').value = '';
    $('unread').checked = false;
    filter();
  }

  for (const li of papers) {
    const label = document.createElement('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.checked = read.has(li.id);
    box.setAttribute('aria-label', `I’ve read this: ${li.querySelector('h3').textContent}`);
    label.className = 'tick';
    label.append(box, ' I’ve read this');
    const first = document.querySelector(`.first a[href="#${li.id}"]`)?.parentElement;
    const shade = () => { for (const row of [li, first]) row?.classList.toggle('read', box.checked); };
    shade();
    box.onchange = () => {
      read[box.checked ? 'add' : 'delete'](li.id);
      shade();
      try { localStorage.setItem(KEY, JSON.stringify([...read])); } catch { /* the tick lasts until the page closes */ }
      show();
      // The ticked paper has just been hidden, so move on to the next one instead of losing the focus.
      if (li.hidden) (papers.slice(papers.indexOf(li)).find(p => !p.hidden)?.querySelector('.tick input') || $('unread')).focus();
    };
    li.append(label);
  }
  $('q').oninput = $('kind').onchange = filter;
  $('unread').onchange = show;
  $('all').onclick = () => { reset(); $('q').focus(); };
  // A link to a paper or group that a filter has hidden clears the filter first.
  document.addEventListener('click', event => {
    const link = event.target.closest('a[href*="#"]');
    if (link && link.pathname === location.pathname && document.getElementById(link.hash.slice(1))?.closest('[hidden]')) reset();
  });
  $('find').hidden = false;
  show();
})();
