(() => {
  const $ = selector => document.querySelector(selector);
  const cohorts = [...document.querySelectorAll('#cohort button')];
  const units = $('#units');
  const coverage = $('#coverage');
  const fmt = v => Number(v.toPrecision(2)).toString();
  // Both charts share this axis, so a multiple sits at the same place in each.
  const ratioX = v => (Math.log2(v) + 1) / 6 * 100 + '%';
  let limitedOnly = false;

  function drawAxis(axis, values, x, unit) {
    axis.replaceChildren(...values.map(v => {
      const tick = document.createElement('span');
      tick.style.left = x(v);
      tick.textContent = fmt(v) + unit;
      return tick;
    }));
  }

  function addRow(chart, text) {
    const row = document.createElement('div');
    const label = document.createElement('span');
    const track = document.createElement('div');
    const value = document.createElement('strong');
    row.className = 'run';
    track.className = 'track';
    track.setAttribute('role', 'img');
    label.textContent = text;
    row.append(label, track, value);
    chart.append(row);
    return {row, label, track, value};
  }

  function addAxis(chart, className) {
    const axis = document.createElement('div');
    axis.className = className;
    chart.append(axis);
    return axis;
  }

  const ratios = [1, 2, 4, 8, 16, 32];
  const names = addAxis($('#meter-plot'), 'axis names');
  const axis = addAxis($('#meter-plot'), 'axis');
  const runName = run => [run.gpu.toUpperCase().replace('_', ' '), run.workload, run.mode.toLowerCase()].join(', ');
  const rows = [...meterRuns].sort((a, b) => a.estimate / a.measured_j - b.estimate / b.measured_j).map(run => {
    const parts = addRow($('#meter-plot'), runName(run));
    const [lo, hi] = run.gramly_default_band;
    const desc = 'Meter ' + fmt(run.measured_j) + ', estimate ' + fmt(run.estimate) + ', range ' +
      fmt(lo) + ' to ' + fmt(hi) + ' joules per output token';
    parts.track.setAttribute('aria-label', desc);
    parts.track.title = desc;
    parts.track.append(document.createElement('i'));
    return {...parts, lo, mid: run.estimate, hi, meter: run.measured_j, limited: run.cap_w != null};
  });

  function draw() {
    const relative = units.value === 'ratio';
    const x = relative ? ratioX : v => (Math.log2(v) + 5) / 10 * 100 + '%';
    drawAxis(axis, relative ? ratios : [0.03125, 0.125, 0.5, 2, 8, 32], x, relative ? '×' : ' J');
    const shown = rows.filter(r => !limitedOnly || r.limited);
    for (const r of rows) {
      r.row.hidden = !shown.includes(r);
      const scale = relative ? r.meter : 1;
      for (const key of ['lo', 'mid', 'hi', 'meter']) r.track.style.setProperty('--' + key, x(r[key] / scale));
      r.value.textContent = relative ? fmt(r.mid / r.meter) + '×' : fmt(r.mid) + ' J';
    }
    const first = shown[0];
    names.replaceChildren(...[['Meter', first.meter], ['Our estimate', first.mid]].map(([text, v]) => {
      const name = document.createElement('span');
      name.textContent = text;
      name.style.left = x(v / (relative ? first.meter : 1));
      return name;
    }));
    const hits = shown.filter(r => r.lo <= r.meter && r.meter <= r.hi).length;
    const misses = shown.map(r => r.mid / r.meter);
    const count = hits + ' of ' + shown.length;
    if (coverage.firstElementChild.textContent !== count) coverage.firstElementChild.textContent = count;
    $('#miss').textContent = 'Our estimates before fleet idle ran ' + Math.min(...misses).toFixed(1) + ' to ' +
      Math.max(...misses).toFixed(1) + ' times the measured energy.';
    cohorts.forEach(b => b.setAttribute('aria-pressed', (b.value === 'limited') === limitedOnly));
  }

  for (const [name, note, predict] of [
    ['Gramly, if the server is full', 'Experimental', run => run.others.gramly_candidate_roofline],
    ['EcoLogits', 'Default', run => run.others.ecologits_joss2025],
    ['green-ai', 'Default', run => run.others.green_ai_prompt_ext],
    ['Gramly, load unknown', 'Default', run => run.estimate]
  ]) {
    const {label, track, value} = addRow($('#estimator-plot'), name);
    const errors = meterRuns.map(run => predict(run) / run.measured_j);
    const typical = Math.exp(errors.reduce((sum, e) => sum + Math.abs(Math.log(e)), 0) / errors.length);
    const detail = document.createElement('small');
    detail.textContent = ' ' + note + ', ' + errors.filter(e => e > 1).length + ' of ' + errors.length + ' high';
    label.append(detail);
    value.textContent = typical.toFixed(1) + '×';
    track.classList.add('dots');
    track.style.setProperty('--meter', ratioX(1));
    track.setAttribute('aria-label', name + ': typical error ' + value.textContent + ',' + detail.textContent);
    errors.forEach((e, i) => {
      const dot = document.createElement('i');
      dot.style.left = ratioX(e);
      dot.title = runName(meterRuns[i]) + ' ' + fmt(e) + '×';
      track.append(dot);
    });
  }
  drawAxis(addAxis($('#estimator-plot'), 'axis'), ratios, ratioX, '×');

  cohorts.forEach(b => b.addEventListener('click', () => {
    limitedOnly = b.value === 'limited';
    draw();
  }));
  units.addEventListener('change', draw);
  draw();
  $('#meters').hidden = $('#estimators').hidden = false;
})();
