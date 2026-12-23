(() => {
  const chart = document.querySelector('#meter-plot');
  const cohort = document.querySelector('#cohort');
  const units = document.querySelector('#units');
  const fmt = v => Number(v.toPrecision(2)).toString();
  const axis = document.createElement('div');
  axis.className = 'axis';
  chart.append(axis);
  const rows = meterRuns.map(run => {
    const row = document.createElement('div');
    row.className = 'run';
    const label = document.createElement('span');
    label.textContent = [run.gpu.toUpperCase().replace('_',' '), run.workload, run.mode].join(' · ');
    const track = document.createElement('div');
    track.className = 'track';
    const value = document.createElement('strong');
    row.append(label, track, value);
    chart.append(row);
    const [lo, hi] = run.gramly_default_band;
    const mid = run.estimate;
    const meter = run.measured_j;
    const desc = 'Meter ' + fmt(meter) + ', estimate ' + fmt(mid) + ', range ' +
      fmt(lo) + ' to ' + fmt(hi) + ' joules per output token';
    track.setAttribute('role', 'img');
    track.setAttribute('aria-label', desc);
    track.title = desc;
    return {row, track, value, lo, mid, hi, meter, limited: run.cap_w != null};
  });

  function draw() {
    const relative = units.value === 'ratio';
    const low = relative ? -1 : -5;
    const high = 5;
    const x = v => (Math.log2(v) - low) / (high - low) * 100 + '%';
    axis.replaceChildren();
    for (let i = low; i <= high; i += relative ? 1 : 2) {
      const tick = document.createElement('span');
      tick.style.left = x(2 ** i);
      tick.textContent = fmt(2 ** i) + (relative ? '×' : ' J');
      axis.append(tick);
    }
    let n = 0, hits = 0;
    for (const {row, track, value, lo, mid, hi, meter, limited} of rows) {
      row.hidden = cohort.value === 'limited' && !limited;
      if (row.hidden) continue;
      n++;
      if (lo <= meter && meter <= hi) hits++;
      const scale = relative ? meter : 1;
      for (const [key, v] of Object.entries({lo, mid, hi, meter})) {
        track.style.setProperty('--' + key, x(v / scale));
      }
      value.textContent = relative ? fmt(mid / meter) + '×' : fmt(mid) + ' J';
    }
    document.querySelector('#coverage').textContent = hits + ' of ' + n +
      ' meter readings fell inside the estimated range.';
  }
  cohort.addEventListener('change', draw);
  units.addEventListener('change', draw);
  draw();
  document.querySelector('#meters').hidden = false;
})();
