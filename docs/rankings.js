(() => {
  const byId = id => document.getElementById(id);
  // Existing bookmarks point at sections of the old calculator homepage.
  function followBookmark() {
    const id = location.hash.slice(1);
    if (id && !byId(id) && !id.startsWith(':~:')) {
      location.replace('./calculator.html' + location.search + location.hash);
    }
  }
  followBookmark();
  window.addEventListener('hashchange', followBookmark);

  const rubric = JSON.parse(byId('rubric').textContent);
  const criteria = [...document.querySelectorAll('#criteria button')];
  const rows = [...document.querySelectorAll('.company')];
  const search = byId('search');
  const lead = document.querySelector('.lead');
  const initial = [...lead.childNodes];
  const dots = document.createElement('div');
  const legend = document.createElement('div');
  dots.id = 'dots';
  legend.id = 'legend';
  byId('groups').append(dots, legend);
  const companies = rows.map(row => {
    const name = row.querySelector('strong').textContent;
    const dot = document.createElement('span');
    dot.append(row.querySelector('img').cloneNode());
    dots.append(dot);
    const bars = [...row.querySelectorAll('i')];
    const grades = bars.map(bar => Number(bar.dataset.grade));
    row.addEventListener('pointerenter', () => dot.classList.add('highlight'));
    row.addEventListener('pointerleave', () => dot.classList.remove('highlight'));
    return {row, name, grades, bars, dot};
  });
  let current = 0;
  let filter = null;
  const levels = [0, 1, 2, 3].map(level => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.level = level;
    button.addEventListener('click', () => {
      filter = filter === level ? null : level;
      applyFilter();
    });
    legend.append(button);
    return button;
  });

  function applyFilter() {
    const query = search.value.trim().toLowerCase();
    const key = criteria[current].dataset.key;
    const label = filter === null ? '' : rubric[key][filter];
    let visible = 0;
    for (const {row, name, grades, dot} of companies) {
      row.hidden = (filter !== null && grades[current] !== filter) || !name.toLowerCase().includes(query);
      dot.classList.toggle('dim', row.hidden);
      if (!row.hidden) visible++;
    }
    levels.forEach((b, i) => b.setAttribute('aria-pressed', i === filter));
    byId('matches').textContent = (visible ? visible + ' shown' : 'No matches') +
      (label ? ' · ' + (filter === 0 ? 'No qualifying disclosure' : label) : '');
    byId('matches').parentElement.hidden = !query && filter === null;
    for (const section of byId('rankings').children) {
      const count = section.querySelectorAll('.company:not([hidden])').length;
      section.querySelector('h3 span').textContent = count;
      section.hidden = !count;
    }
  }

  function select(index) {
    current = index;
    filter = null;
    const selected = criteria[index];
    const key = selected.dataset.key;
    const labels = rubric[key].map(s => s[0].toUpperCase() + s.slice(1));
    if (index === 0) lead.replaceChildren(...initial);
    else lead.textContent = selected.dataset.finding;
    byId('measure').textContent = selected.textContent;
    criteria.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    const ordered = companies.filter(c => Number.isFinite(c.grades[index]))
      .sort((a, b) => a.grades[index] - b.grades[index]);
    byId('population').textContent = ordered.length + (ordered.length === companies.length ? ' companies' : ' makers');
    const columns = Math.ceil(Math.sqrt(ordered.length * 1.8));
    dots.style.aspectRatio = columns + '/' + Math.ceil(ordered.length / columns);
    companies.forEach(({dot, grades, bars}) => {
      dot.hidden = !Number.isFinite(grades[index]);
      bars.forEach((bar, i) => bar.classList.toggle('chosen', i === index && !dot.hidden));
    });
    ordered.forEach(({dot, name, grades}, j) => {
      dot.dataset.level = grades[index];
      dot.title = name + ' · ' + labels[grades[index]];
      dot.style.width = 100 / columns + '%';
      dot.style.transform = 'translate(' + j % columns * 100 + '%, ' + Math.floor(j / columns) * 100 + '%)';
    });
    levels.forEach((button, i) => {
      const count = ordered.filter(c => c.grades[index] === i).length;
      const number = document.createElement('b');
      number.textContent = count;
      button.replaceChildren(number, i ? labels[i] : 'No disclosure found');
      button.disabled = !count;
    });
    byId('explain').textContent = 'Each logo represents one company. Select a group to filter the rankings.' +
      (ordered.length === companies.length ? '' : ' This criterion applies only to makers.');
    applyFilter();
  }

  criteria.forEach((b, i) => b.addEventListener('click', () => select(i)));
  search.addEventListener('input', applyFilter);
  byId('reset').addEventListener('click', () => {
    search.value = '';
    filter = null;
    applyFilter();
    search.focus();
  });
  select(0);
  for (const id of ['distribution', 'criteria', 'finder']) byId(id).hidden = false;
})();
