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
  const sections = [...byId('rankings').children];
  const orders = [...document.querySelectorAll('#order button')];
  let current = 0;
  let filter = null;
  let byCriterion = false;

  const companies = rows.map(row => {
    const model = row.querySelector('strong > span')?.firstChild.textContent;
    const name = (model ? model + ', ' : '') + row.dataset.name;
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.addEventListener('click', () => {
      if (row.hidden) clearFilters();
      row.open = true;
      const summary = row.querySelector('summary');
      summary.scrollIntoView({block: 'center'});
      summary.focus({preventScroll: true});
    });
    dot.append(row.querySelector('img').cloneNode());
    const bars = [...row.querySelectorAll('i')];
    const grades = bars.map(bar => Number(bar.dataset.grade));
    const rank = row.querySelector('summary span').firstChild;
    const range = rank.nextSibling;
    const value = row.querySelector('summary b');
    row.addEventListener('pointerenter', () => dot.classList.add('highlight'));
    row.addEventListener('pointerleave', () => dot.classList.remove('highlight'));
    return {row, name, grades, bars, dot, rank, range, value, overall: [rank.textContent, value.textContent]};
  });

  // Best level first, so an empty top row reads as a finding.
  const levels = [3, 2, 1, 0].map(level => {
    const group = document.createElement('div');
    const button = document.createElement('button');
    const logos = document.createElement('div');
    group.className = 'level';
    group.dataset.level = level;
    button.type = 'button';
    logos.className = 'logos';
    button.addEventListener('click', () => {
      filter = filter === level ? null : level;
      applyFilter();
    });
    group.append(button, logos);
    byId('levels').append(group);
    return {level, button, logos};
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
    levels.forEach(({level, button}) => button.setAttribute('aria-pressed', level === filter));
    byId('matches').textContent = (visible ? visible + ' shown' : 'No matches') +
      (label ? ' · ' + (filter === 0 ? 'Nothing found that counts' : label) : '');
    byId('matches').parentElement.hidden = !query && filter === null;
    for (const section of sections) {
      const count = section.querySelectorAll('.company:not([hidden])').length;
      section.querySelector('h3 span').textContent = count;
      section.hidden = !count;
    }
  }

  function clearFilters() {
    search.value = '';
    filter = null;
    applyFilter();
  }

  // Criteria that do not apply to a group leave it in overall order.
  function applyOrder() {
    orders.forEach(b => b.setAttribute('aria-pressed', (b.dataset.order === 'criterion') === byCriterion));
    for (const section of sections) {
      const group = companies.filter(c => section.contains(c.row));
      const graded = byCriterion && group.every(c => Number.isFinite(c.grades[current]));
      const ordered = graded ? [...group].sort((a, b) => b.grades[current] - a.grades[current]) : group;
      for (const {row, rank, range, value, grades, overall} of ordered) {
        section.append(row);
        rank.textContent = graded ? 1 + group.filter(c => c.grades[current] > grades[current]).length : overall[0];
        range.hidden = graded; // The range is for the overall score.
        value.textContent = graded ? grades[current] + '/3' : overall[1];
      }
    }
  }

  // Short labels for the chart. Buttons and company evidence retain the full rubric.
  const levelLabels = {
    per_request_energy: ['Headline figure', 'Method published', 'API per request'],
    location: ['Country', 'Region or grid', 'Per request'],
    hardware: ['Fleet', 'Per model', 'Per endpoint'],
    model_size: ['Size class', 'Total parameters', 'Total and active'],
    pue: ['Fleet average', 'Region or site', 'Site, assured'],
    accounting: ['Annual claim', 'Both methods', 'Hourly share'],
    water_embodied: ['Fleet total', 'Per request', 'Assured per request'],
    training: ['Final run', 'Run by stage', 'Full development']
  };

  function select(index) {
    current = index;
    filter = null;
    const selected = criteria[index];
    const key = selected.dataset.key;
    const labels = rubric[key].map(s => s[0].toUpperCase() + s.slice(1));
    const [count] = selected.dataset.finding.match(/^\d+ of \d+/);
    const number = document.createElement('span');
    number.textContent = count;
    lead.replaceChildren(number, selected.dataset.finding.slice(count.length));
    criteria.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    orders[1].textContent = selected.textContent;
    for (const section of sections) {
      const heads = [...section.querySelectorAll('[data-head]')];
      heads.forEach(head => head.classList.toggle('chosen', head.dataset.head === key));
      section.classList.toggle('picked', heads.some(head => head.dataset.head === key));
    }
    for (const {row, bars} of companies) {
      bars.forEach((bar, i) => bar.classList.toggle('chosen', i === index));
      for (const item of row.querySelectorAll('[data-criterion]')) {
        item.classList.toggle('selected', item.dataset.criterion === key);
      }
    }
    for (const {level, button, logos} of levels) {
      const group = companies.filter(c => c.grades[index] === level);
      const total = document.createElement('b');
      const title = level ? labels[level] : 'Nothing found that counts';
      total.textContent = group.length;
      button.replaceChildren(total, level ? levelLabels[key][level - 1] : 'None found');
      button.title = title;
      button.setAttribute('aria-label', group.length + ' ' + title);
      button.disabled = !group.length;
      for (const {dot, name} of group) {
        dot.title = name + ' · ' + title;
        dot.setAttribute('aria-label', dot.title + '. Show evidence');
      }
      const empty = document.createElement('p');
      empty.textContent = 'Nobody yet';
      logos.replaceChildren(...(group.length ? group.map(c => c.dot) : [empty]));
    }
    applyFilter();
    applyOrder();
  }

  criteria.forEach((b, i) => b.addEventListener('click', () => select(i)));
  orders.forEach(b => b.addEventListener('click', () => {
    byCriterion = b.dataset.order === 'criterion';
    applyOrder();
  }));
  search.addEventListener('input', applyFilter);
  byId('reset').addEventListener('click', () => {
    clearFilters();
    search.focus();
  });
  select(0);
  for (const id of ['criteria', 'levels', 'order', 'finder']) byId(id).hidden = false;
})();
