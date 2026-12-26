// Enhance the pre-rendered tables. No requests, storage or recalculation of the study.
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const study = JSON.parse(byId('study').textContent);
  const number = new Intl.NumberFormat('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const fmt = n => number.format(n);
  const rows = new Map([...byId('providers').rows].map(row => [row.dataset.provider, row]));
  const more = byId('show-all');
  let expanded = false;

  function compare() {
    const model = byId('model').value;
    const prefix = byId('assumption').value;
    const record = model ? study.models.find(m => m.model === model) : study.routing;
    const before = record[prefix + 'base_mg'];
    const after = record[prefix + 'known_mg'];
    byId('gain').textContent = fmt(before ? Math.max(0, 100 * (before - after) / before) : 0) + '%';
    byId('before').textContent = fmt(before) + ' mg';
    byId('after').textContent = fmt(after) + ' mg';
    byId('after-label').textContent = prefix === 'noisy_' ? 'With fallible reports' : 'With every zone known';
    byId('noise').hidden = prefix !== 'noisy_';
    byId('direction').textContent = before > after ? 'lower expected emissions' : 'change in expected emissions';
    const count = prefix === 'capped_' ? record.capped_endpoints : record.endpoints;
    byId('helped').textContent = model ?
      count + (count === 1 ? ' eligible endpoint' : ' eligible endpoints') :
      record[prefix + 'helped'] + ' of ' + record.models + ' models benefit';
    const key = prefix + 'reduction_mg';
    const view = model ? study.by_model.filter(r => r.model === model) : study.providers.slice();
    view.sort((a, b) => b[key] - a[key] || a.provider.localeCompare(b.provider, 'en'));
    const peak = view[0][key] || 1;
    const limited = prefix === 'capped_';
    const body = byId('providers');
    body.replaceChildren();
    byId('offered-title').textContent = limited ? 'Eligible models' : 'Models offered';
    view.forEach((r, i) => {
      const row = rows.get(r.provider);
      const eligible = model ? Number(!limited || r.eligible) : limited ? r.eligible_models : r.models;
      row.querySelector('.offered').textContent = eligible;
      row.querySelector('td:last-child span').textContent = eligible ? fmt(r[key]) : 'Over cap';
      row.querySelector('i').style.width = (100 * r[key] / peak) + '%';
      row.hidden = !expanded && i >= 6;
      body.append(row);
    });
    more.hidden = view.length <= 6;
    more.setAttribute('aria-expanded', String(expanded));
    more.textContent = expanded ? 'Show first six' : 'Show all ' + view.length + ' suppliers';
  }
  byId('choices').hidden = false;
  byId('choices').addEventListener('change', () => { expanded = false; compare(); });
  more.addEventListener('click', () => { expanded = !expanded; compare(); });
  compare();

  function allocate() {
    const all = document.querySelector('input[name="allocation"]:checked').value === 'all';
    const m = study.allocation;
    const assigned = all ? m.full_kwh : m.active_kwh;
    byId('assigned-bar').style.width = (100 * assigned / m.full_kwh) + '%';
    byId('intensity').textContent = fmt(all ? m.all_wh : m.active_wh);
    byId('assigned').textContent = fmt(assigned) + ' kWh';
    byId('separate').textContent = fmt(all ? 0 : m.idle_only_kwh) + ' kWh';
  }
  byId('alloc-choice').hidden = false;
  byId('alloc-choice').addEventListener('change', allocate);
  allocate();

  const factors = [...document.querySelectorAll('.catalogue details')];
  const source = byId('source');
  const search = byId('factor-search');
  function filter() {
    const term = search.value.toLowerCase().trim();
    let count = 0;
    for (const row of factors) {
      row.hidden = (source.value && source.value !== row.dataset.source) || !row.textContent.toLowerCase().includes(term);
      if (!row.hidden) count++;
    }
    byId('no-factors').hidden = count !== 0;
    byId('factor-count').textContent = count + ' of ' + factors.length + ' factors';
  }
  byId('factor-controls').hidden = false;
  source.addEventListener('change', filter);
  search.addEventListener('input', filter);
  filter();
  function openLink() {
    const row = factors.find(f => '#' + f.id === location.hash);
    if (!row) return;
    source.value = search.value = '';
    filter();
    row.open = true;
    row.scrollIntoView();
  }
  window.addEventListener('hashchange', openLink);
  openLink();
})();
