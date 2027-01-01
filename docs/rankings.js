(() => {
  const byId = id => document.getElementById(id);
  const rubric = JSON.parse(byId('rubric').textContent);
  const criteria = [...document.querySelectorAll('#criteria button')];
  const sections = [...byId('rankings').children];
  const orders = [...document.querySelectorAll('#order button')];
  const search = byId('search');
  const type = byId('type');
  const breakdown = document.querySelector('.breakdown');
  const phone = window.matchMedia('(max-width: 44rem)');
  const archive = byId('other-models');
  const otherModels = [...archive.querySelectorAll('tbody tr')];
  let archiveWasOpen = archive.open;
  let current = 0;
  let filter = null;
  let byCriterion = false;

  function reveal(row) {
    if (row.hidden) clearFilters();
    row.open = true;
    const summary = row.querySelector('summary');
    summary.scrollIntoView({block: 'center'});
    summary.focus({preventScroll: true});
  }

  // An average such as 0.3 sits at 1/3: something is published, but not for every model.
  const levelOf = grade => grade > 0 ? Math.max(1, Math.floor(grade)) : grade;
  const companies = [...document.querySelectorAll('.company')].map(row => {
    const model = row.querySelector('strong small')?.textContent;
    const name = row.dataset.name + (model ? ', ' + model : '');
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.addEventListener('click', () => reveal(row));
    const shortName = document.createElement('span');
    shortName.textContent = row.dataset.name;
    dot.append(row.querySelector('img').cloneNode(), shortName);
    const bars = [...row.querySelectorAll('[data-grade]')];
    const grades = bars.map(bar => Number(bar.dataset.grade));
    const rank = row.querySelector('summary span').firstChild;
    const range = rank.nextSibling;
    const grade = row.querySelector('.grade');
    const checks = [...row.querySelectorAll('.criterion')];
    row.addEventListener('pointerenter', () => dot.classList.add('highlight'));
    row.addEventListener('pointerleave', () => dot.classList.remove('highlight'));
    const pending = !!row.querySelector('.pending');
    return {row, name, grades, bars, checks, dot, rank, range, grade, pending, overall: rank.textContent};
  });

  // Keep a single row of logos until the reader asks to see the whole group.
  // The grade filter always covers every company, including the hidden logos.
  function fitLogos({logos, more, members, level}) {
    const width = logos.clientWidth;
    const named = members.length <= 4 && width >= 265;
    logos.classList.toggle('named', named);
    const fits = named ? members.length : Math.max(1, Math.floor((width + 4) / 36));
    const limit = level === 0 ? 0 : members.length <= fits ? fits : Math.max(0, Math.floor((width - 50) / 36));
    const expanded = more.getAttribute('aria-expanded') === 'true';
    members.forEach(({dot}, i) => { dot.hidden = !expanded && i >= limit; });
    more.hidden = members.length <= limit;
    more.textContent = expanded ? 'Less' : level === 0 ? 'View all ' + members.length : '+' + (members.length - limit);
    more.setAttribute('aria-label', expanded ? 'Less, show fewer companies'
      : level === 0 ? more.textContent + ' companies' : more.textContent + ', show all ' + members.length + ' companies');
  }

  const levels = [3, 2, 1, 0].map(level => {
    const group = document.createElement('div');
    const button = document.createElement('button');
    const logos = document.createElement('div');
    const more = document.createElement('button');
    const chartRow = {level, button, logos, more, members: []};
    group.className = 'level';
    group.dataset.level = level;
    button.type = more.type = 'button';
    logos.className = 'logos';
    more.className = 'more';
    button.addEventListener('click', () => {
      filter = filter === level ? null : level;
      applyFilter();
    });
    more.addEventListener('click', () => {
      more.setAttribute('aria-expanded', more.getAttribute('aria-expanded') !== 'true');
      fitLogos(chartRow);
    });
    group.append(button, logos);
    byId('levels').append(group);
    return chartRow;
  });

  const incomplete = document.querySelector('.incomplete');
  incomplete.addEventListener('click', () => {
    filter = filter === 'incomplete' ? null : 'incomplete';
    applyFilter();
  });

  function applyFilter() {
    const query = search.value.trim().toLowerCase();
    const key = criteria[current].dataset.key;
    const filtering = query || filter !== null || type.value;
    let visible = 0;
    for (const {row, name, grades, dot, pending} of companies) {
      const gradeMatch = filter === 'incomplete' ? pending
        : filter === null || levelOf(grades[current]) === filter;
      row.hidden = !gradeMatch || !name.toLowerCase().includes(query) ||
        !!type.value && row.dataset.type !== type.value;
      dot.classList.toggle('dim', row.hidden);
      if (!row.hidden) visible++;
    }
    levels.forEach(({level, button}) => button.setAttribute('aria-pressed', level === filter));
    incomplete.setAttribute('aria-pressed', filter === 'incomplete');
    const failed = companies.filter(c => !c.row.hidden && c.pending).length;
    incomplete.hidden = !failed && filter !== 'incomplete';
    incomplete.textContent = filter === 'incomplete' ? '* Showing incomplete rechecks' :
      '* ' + failed + (failed === 1 ? ' company' : ' companies') + ' with incomplete rechecks';
    for (const section of sections) {
      const count = section.querySelectorAll('.company:not([hidden])').length;
      const size = section.querySelectorAll('.company').length;
      section.querySelector('h3 span').textContent = count === size ? size : count + ' of ' + size;
      section.hidden = !count;
      document.querySelector('.jump a[href="#' + section.id + '"]').hidden = !count;
    }

    // Never substitute one model's grade for the average used in a maker's rank.
    if (!archive.hidden && !archive.hasAttribute('data-filtered')) archiveWasOpen = archive.open;
    archive.toggleAttribute('data-filtered', !!filtering);
    let older = 0;
    for (const tr of otherModels) {
      const name = tr.cells[0].textContent + ' ' + tr.cells[1].textContent;
      tr.hidden = filter !== null || !!type.value || !name.toLowerCase().includes(query);
      if (!tr.hidden) older++;
    }
    archive.hidden = !older;
    archive.open = filtering ? !!older : archiveWasOpen;
    const label = filter === 'incomplete' ? 'Recheck incomplete' : filter === 0 ? 'No qualifying evidence' : rubric[key][filter];
    const results = [];
    if (visible) results.push(visible + (visible === 1 ? ' company' : ' companies'));
    if (older) results.push(older + (older === 1 ? ' other model' : ' other models'));
    byId('matches').textContent = filtering ? (results.join(' and ') || 'No matches') +
      (label ? ' · ' + label : '') + (visible ? ' · Ranks unchanged' : '') : '';
    byId('reset').hidden = !filtering;
  }

  function clearFilters() {
    search.value = '';
    type.value = '';
    filter = null;
    applyFilter();
  }

  // Maker-only criteria leave the host list in overall order, with its own heading.
  function applyOrder() {
    orders.forEach(b => b.setAttribute('aria-pressed', (b.dataset.order === 'criterion') === byCriterion));
    for (const section of sections) {
      const group = companies.filter(c => section.contains(c.row));
      const graded = byCriterion && group.every(c => Number.isFinite(c.grades[current]));
      const ordered = graded ? [...group].sort((a, b) => b.grades[current] - a.grades[current]) : group;
      section.classList.toggle('by-grade', graded);
      for (const {row, rank, range, grades, overall} of ordered) {
        section.append(row);
        rank.textContent = graded ? 1 + group.filter(c => c.grades[current] > grades[current]).length : overall;
        range.hidden = graded;
      }
    }
  }

  const levelLabels = {
    per_request_energy: ['A figure', 'With boundary and length', 'Allocated from readings'],
    location: ['Country', 'Region or grid', 'Per request'],
    hardware: ['Fleet', 'Per model', 'Per endpoint'],
    model_size: ['Size class', 'Total parameters', 'Total and active'],
    pue: ['Fleet average', 'Region or site', 'Site, assured'],
    accounting: ['Annual claim', 'Both methods', 'Hourly share'],
    water_embodied: ['Fleet total', 'Per request', 'Assured per request'],
    training: ['Final run', 'Run by stage', 'Full development']
  };
  const columnLabels = {per_request_energy: 'Energy', location: 'Location', hardware: 'Chips',
    model_size: 'Size', pue: 'Facility', accounting: 'Carbon', water_embodied: 'Water+', training: 'Training'};

  function select(index) {
    current = index;
    filter = null;
    const selected = criteria[index];
    const key = selected.dataset.key;
    const count = selected.dataset.finding.match(/^\d+ of \d+/)?.[0] ?? '';
    const number = document.createElement('span');
    number.textContent = count;
    document.querySelector('.lead').replaceChildren(number, selected.dataset.finding.slice(count.length));
    criteria.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    orders[1].textContent = selected.textContent;
    for (const section of sections) {
      const measure = section.querySelector('.measure');
      const applies = section.querySelector('[data-head="' + key + '"]');
      measure.querySelector('span').textContent = applies ? columnLabels[key] : 'N/A';
      measure.title = applies ? selected.textContent : 'Applies to model makers only';
      for (const head of section.querySelectorAll('[data-head]')) {
        head.classList.toggle('chosen', head.dataset.head === key);
      }
    }
    for (const {row, bars, checks, grade, grades} of companies) {
      bars.forEach((bar, i) => bar.classList.toggle('chosen', i === index));
      const active = checks.find(check => check.dataset.criterion === key);
      const failed = !!active?.querySelector('.warning');
      grade.textContent = active ? grades[index] + '/3' : '–';
      grade.classList.toggle('flagged', failed);
      grade.title = selected.textContent + ' · ' + (active ? grades[index] + ' of 3' : 'Not applicable') +
        (failed ? ' · Recheck incomplete' : '');
      grade.setAttribute('aria-label', grade.title);
      for (const check of checks) {
        check.classList.toggle('selected', check === active);
        check.open = check === active;
      }
      const list = row.querySelector('.checks');
      list.replaceChildren(...checks);
      if (active) list.prepend(active);
    }
    for (const chartRow of levels) {
      const {level, button, logos, more} = chartRow;
      const group = companies.filter(c => levelOf(c.grades[index]) === level);
      chartRow.members = group;
      const total = document.createElement('b');
      const grade = document.createElement('span');
      grade.textContent = level + '/3';
      const title = level ? rubric[key][level] : 'No qualifying evidence';
      total.textContent = group.length;
      button.replaceChildren(grade, level ? levelLabels[key][level - 1] : 'None found', total);
      button.title = title + ' (' + group.length + (group.length === 1 ? ' company)' : ' companies)');
      button.disabled = !group.length;
      for (const {dot, name} of group) {
        dot.title = name + ' · ' + title;
        dot.setAttribute('aria-label', dot.title + '. Show evidence');
      }
      more.setAttribute('aria-expanded', 'false');
      logos.replaceChildren(...group.map(c => c.dot), more);
      fitLogos(chartRow);
    }
    const [full, two, one, zero] = levels.map(level => level.members.length);
    const scope = full + two + one + zero === companies.length ? 'Both rankings' : 'Model makers';
    document.querySelector('.scope').textContent = scope;
    document.querySelector('.chart-scope').textContent = scope + ' · Companies by grade';
    document.querySelector('.distribution').textContent =
      zero + ' none · ' + one + ' at 1/3 · ' + two + ' at 2/3 · ' + full + ' full';
    applyFilter();
    applyOrder();
  }

  function followBookmark() {
    const id = location.hash.slice(1);
    if (!id || id.startsWith(':~:')) return;
    const target = byId(id);
    // Existing bookmarks point at sections of the old calculator homepage.
    if (!target) return location.replace('./calculator.html' + location.search + location.hash);
    const row = target.closest('.company');
    if (row) {
      if (row.hidden) clearFilters();
      if (target.dataset.criterion) {
        select(criteria.findIndex(b => b.dataset.key === target.dataset.criterion));
        target.open = true;
      }
      row.open = true;
      target.querySelector('summary').focus({preventScroll: true});
      target.scrollIntoView({block: 'start'});
    }
  }

  criteria.forEach((b, i) => b.addEventListener('click', () => select(i)));
  orders.forEach(b => b.addEventListener('click', () => {
    byCriterion = b.dataset.order === 'criterion';
    applyOrder();
  }));
  search.addEventListener('input', applyFilter);
  type.addEventListener('change', applyFilter);
  for (const key of document.querySelectorAll('.bar-key')) {
    key.addEventListener('keydown', event => {
      if (event.key === 'Escape') key.open = false;
    });
    key.addEventListener('focusout', () => { key.open = false; });
  }
  byId('reset').addEventListener('click', () => {
    clearFilters();
    search.focus();
  });
  for (const id of ['criteria', 'order', 'kind', 'finder']) byId(id).hidden = false;
  breakdown.hidden = false;
  breakdown.open = !phone.matches;
  phone.addEventListener('change', () => { breakdown.open = !phone.matches; });
  breakdown.addEventListener('toggle', () => levels.forEach(fitLogos));
  select(0);
  window.addEventListener('resize', () => levels.forEach(fitLogos));
  followBookmark();
  window.addEventListener('hashchange', followBookmark);
})();
