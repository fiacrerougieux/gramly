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
  const profile = byId('profile');
  const dots = document.createElement('div');
  const legend = document.createElement('div');
  dots.id = 'dots';
  legend.id = 'legend';
  byId('groups').append(dots, legend);
  const companies = rows.map(row => {
    const name = row.querySelector('strong').textContent;
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.setAttribute('aria-haspopup', 'dialog');
    dot.addEventListener('click', () => {
      const role = row.closest('section').id === 'hosts' ? 'Inference host' : 'Model maker';
      const score = row.querySelector('summary b').textContent;
      byId('company-name').textContent = name + ' · ' + score;
      const body = byId('company-body');
      const evidence = row.querySelector('.evidence').cloneNode(true);
      evidence.querySelector('[data-criterion="' + criteria[current].dataset.key + '"]').classList.add('selected');
      evidence.prepend(role + ' · ');
      body.replaceChildren(evidence);
      profile.showModal();
      body.scrollTop = 0;
    });
    dot.append(row.querySelector('img').cloneNode());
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

  // Keep the legend compact. Buttons and company evidence retain the full rubric.
  const legendLabels = {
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
    lead.textContent = selected.dataset.finding;
    byId('measure').textContent = selected.textContent;
    criteria.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    const ordered = companies.filter(c => Number.isFinite(c.grades[index]))
      .sort((a, b) => a.grades[index] - b.grades[index]);
    // Keep both groups in a landscape grid, including the 20 makers (7 by 3).
    const columns = Math.ceil(ordered.length / Math.round(Math.sqrt(ordered.length / 1.8)));
    dots.style.aspectRatio = columns + '/' + Math.ceil(ordered.length / columns);
    companies.forEach(({dot, grades, bars}) => {
      dot.hidden = !Number.isFinite(grades[index]);
      bars.forEach((bar, i) => bar.classList.toggle('chosen', i === index && !dot.hidden));
    });
    ordered.forEach(({dot, name, grades}, j) => {
      dots.append(dot); // Keep keyboard navigation in visual order.
      dot.dataset.level = grades[index];
      dot.title = name + ' · ' + (grades[index] ? labels[grades[index]] : 'No disclosure found');
      dot.setAttribute('aria-label', dot.title);
      dot.style.width = 100 / columns + '%';
      dot.style.transform = 'translate(' + j % columns * 100 + '%, ' + Math.floor(j / columns) * 100 + '%)';
    });
    levels.forEach((button, i) => {
      const count = ordered.filter(c => c.grades[index] === i).length;
      const number = document.createElement('b');
      number.textContent = count;
      button.replaceChildren(number, i ? legendLabels[key][i - 1] : 'None found');
      button.title = i ? labels[i] : 'No disclosure found';
      button.setAttribute('aria-label', count + ' ' + button.title);
      button.disabled = !count;
    });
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
