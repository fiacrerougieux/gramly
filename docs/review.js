(() => {
  'use strict';
  const review = InferenceReview;
  const el = id => document.getElementById(id);
  const catalogue = JSON.parse(el('supplier-coverage').textContent);
  const set = (id, text) => { el(id).textContent = text; };
  const kg = value => value == null ? 'Unknown' : value + ' kg';
  const count = value => BigInt(value).toLocaleString('en-US');
  const control = {period: 'period', basis: 'basis', trigger: 'trigger_kg', invoice: 'invoice_ref'};
  let state = review.blank();
  let dirty = false;
  let reading = false;

  function message(text = '') {
    set('message', text);
    el('message').hidden = !text;
    if (text) el('message').scrollIntoView({block: 'nearest'});
  }

  function outcome(result) {
    const {status, covered_kg, maximum_kg, gap_kg, uncovered_tokens, break_even_g_per_1000: rate} = result;
    const intensity = rate !== null && ['needs_evidence', 'limit_reaches'].includes(status);
    const descriptions = {
      unresolved: ['Review incomplete', 'Resolve the items below before comparing this month with your trigger.'],
      reached: ['Trigger reached', 'Supplier allocations alone reach the trigger. Investigate before closing this review.'],
      below: ['Below your trigger', 'All services are accounted for using the allocations entered. Retain the supporting records.'],
      below_with_limits: ['Below your trigger with limits', 'Even the combined maximum stays below the trigger, conditional on the documented limits. Verify those limits.'],
      limit_reaches: ['A limit could reach the trigger', 'The maximum reaches or exceeds your trigger. Ask for an actual allocation before drawing a conclusion.'],
      needs_evidence: ['Break-even intensity', '']
    };
    const [title, explanation] = descriptions[status];
    const remaining = uncovered_tokens === null ? '' :
      'The ' + count(uncovered_tokens) + ' tokens without a separate allocation would have to average this much to reach ' +
      kg(state.trigger_kg) + ' CO2e. ';
    set('verdict', title);
    set('figure', intensity ? Number(rate.toPrecision(6)).toString() :
      status === 'unresolved' ? 'Pending' : status === 'below_with_limits' ? maximum_kg : covered_kg);
    set('unit', intensity ? 'g CO2e per 1,000 tokens' : status === 'unresolved' ? '' :
      status === 'below_with_limits' ? 'kg CO2e maximum' : 'kg CO2e allocated');
    set('meaning', (intensity ? remaining : '') + (explanation || 'Ask the supplier for an allocation. The outcome is still open.'));
    el('meter').hidden = gap_kg === null;
    if (gap_kg !== null) {
      set('allocated', kg(covered_kg));
      set('remaining', kg(gap_kg));
      el('known-bar').style.width = Math.min(100, Number(covered_kg) / Number(state.trigger_kg) * 100) + '%';
    }
    el('limit-result').hidden = status !== 'limit_reaches';
    set('limit-result', 'Combined maximum ' + kg(maximum_kg) + ' CO2e.');
  }

  function summary(node, row, {problems, deployment_limit_kg: limit}) {
    const hasAmount = ['reported', 'limit'].includes(row.kind);
    const power = row.kind === 'power';
    const linked = row.kind === 'included';
    const broader = row.kind === 'broader';
    const title = [row.supplier, row.service, row.account].filter(Boolean).join(' · ');
    node.querySelector('.service-name').textContent = title || 'New service';
    node.querySelector('.service-status').textContent = review.kinds[row.kind];
    const tokens = row.input_tokens && row.output_tokens && !problems.length ?
      count(BigInt(row.input_tokens) + BigInt(row.output_tokens)) + ' tokens' : '';
    node.querySelector('.service-value').textContent = problems.length ? 'Check line' :
      power ? kg(limit) : hasAmount ? kg(row.kg) : linked ? 'Counted once' : tokens;
    node.classList.toggle('problem', problems.length > 0);
    const visible = {amount: hasAmount, evidence: hasAmount || power, power,
      pue: power && row.power_scope === 'it', source: hasAmount || power || linked || broader};
    node.querySelectorAll('[data-for]').forEach(label => { label.hidden = !visible[label.dataset.for]; });
    node.querySelector('.power-advice').hidden = !power;
    node.querySelector('.broader-advice').hidden = !broader;
    node.querySelector('.amount-name').textContent = (row.kind === 'limit' ? 'Maximum' : 'Amount') + ' (kg CO2e)';
    node.querySelector('.reference-name').textContent = broader ? 'Broader statement reference' :
      linked ? 'Parent allocation reference' : 'Source line reference';
    node.querySelector('[data-key="reference"]').required = visible.source;
    node.querySelector('.print-reference').textContent = row.reference;
    const guidance = {
      gap: 'Ask for the service’s allocation for this month, including the method and any exclusions.',
      broader: 'Ask for the inference share and how the supplier allocated it.',
      reported: 'Confirm the source covers this whole service for the selected month and basis. Keep any estimate as a cross-check.',
      limit: 'Use an evidenced ceiling for the whole service. A model’s high scenario is insufficient.',
      power: 'Conditional ceiling ' + kg(limit) + ' CO2e. The entire covered deployment is assigned to this service.',
      included: 'Check that this service sits inside the parent allocation and adds no separate emissions.',
      overlap: 'Check reseller, direct and parent bills against the same activity.'
    };
    node.querySelector('.line-advice').textContent = problems.join(' ') || guidance[row.kind];
  }

  function calculate() {
    const result = review.evaluate(state);
    outcome(result);
    result.rows.forEach(row => summary(el('services').children[row.index], state.records[row.index], row));
    const list = el('issues').querySelector('ul');
    list.replaceChildren();
    for (const text of new Set(result.issues)) {
      const li = document.createElement('li');
      li.textContent = text;
      list.appendChild(li);
    }
    el('issues').hidden = !result.issues.length;
    el('empty').hidden = !!state.records.length;
    el('add').disabled = state.records.length >= review.MAX_ROWS;
    const suppliers = review.suppliers(state);
    el('requests').hidden = suppliers.length === 0;
    const select = el('to-supplier');
    const selected = select.value;
    select.replaceChildren();
    if (suppliers.length > 1) select.add(new Option('Choose a supplier', ''));
    for (const name of suppliers) select.add(new Option(name, name));
    if (suppliers.includes(selected)) select.value = selected;
    enableDownloads();
  }
  function enableDownloads() {
    for (const id of ['template', 'letter', 'register']) el(id).disabled = !el('to-supplier').value;
  }
  el('to-supplier').onchange = enableDownloads;

  function changed(checkAgain = true) {
    dirty = true;
    if (checkAgain) state.confirmed = el('confirmed').checked = false;
    message();
    calculate();
  }

  function supplierNote(node, row) {
    const panel = node.querySelector('.supplier-note');
    const match = review.advice(catalogue, row);
    panel.hidden = !match;
    if (!match) return;
    const {supplier, service, questions} = match;
    panel.querySelector('h3').textContent = supplier.name + ' · Checked ' + supplier.checked;
    const brief = panel.querySelector('.coverage-brief');
    const details = panel.querySelector('details');
    details.open = false;
    const fields = panel.querySelector('dl');
    fields.replaceChildren();
    const list = panel.querySelector('ul');
    list.replaceChildren();
    for (const question of questions) {
      const li = document.createElement('li');
      li.textContent = question;
      list.appendChild(li);
    }
    function sources(parent, ids) {
      for (const id of ids) {
        const source = catalogue.sources[id];
        const link = document.createElement('a');
        // Force https here too, so a bad catalogue entry can never become a script link.
        link.href = 'https://' + source.url.replace(/^https:\/\//i, '');
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        link.textContent = source.locator;
        parent.append(' ', link, ' (' + source.accessed + ')');
      }
    }
    function entry(label, text) {
      const term = document.createElement('dt');
      const value = document.createElement('dd');
      term.textContent = label;
      value.textContent = text;
      fields.append(term, value);
      return value;
    }
    if (!service) {
      brief.textContent = 'This service or SKU has no exact match. Check the named services with your supplier.';
      for (const named of supplier.services) {
        const ids = new Set(Object.values(named.fields).flatMap(field => field.evidence ?? []));
        sources(entry(named.name, ids.size ? 'Sources for this service only.' : 'Coverage unknown.'), ids);
      }
      return;
    }
    const descriptions = {
      documented: 'Documented. ', contradictory: 'Sources disagree. ',
      not_found: 'Unknown. Evidence not found.', could_not_open: 'Unknown. Source could not be opened.'
    };
    for (const [key, label] of Object.entries(catalogue.labels)) {
      const field = service.fields[key];
      const text = descriptions[field.status] + (field.text ?? '');
      const value = key === 'inference_included' ? brief : entry(label, text);
      if (value === brief) brief.textContent = service.name + ' · ' + label + '. ' + text;
      sources(value, field.evidence ?? []);
    }
  }

  function addRow(row) {
    const node = el('service').content.firstElementChild.cloneNode(true);
    supplierNote(node, row);
    const kind = node.querySelector('[data-key="kind"]');
    for (const [value, label] of Object.entries(review.kinds)) kind.add(new Option(label, value));
    node.querySelectorAll('[data-key]').forEach(input => {
      const field = input.dataset.key;
      input.value = row[field];
      input.addEventListener('input', () => {
        if (field === 'kind') {
          for (const k of ['kg', 'reference', 'issued', 'method', ...review.powerFields]) {
            row[k] = node.querySelector('[data-key="' + k + '"]').value = '';
          }
        }
        if (field === 'power_scope' && input.value !== 'it') {
          row.maximum_pue = node.querySelector('[data-key="maximum_pue"]').value = '';
        }
        row[field] = input.value;
        if (field === 'supplier' || field === 'service') supplierNote(node, row);
        changed();
      });
    });
    node.querySelector('.remove').addEventListener('click', () => {
      if (!state.example && !confirm('Remove this service from the review? Check the invoices again.')) return;
      state.records.splice(state.records.indexOf(row), 1);
      node.remove();
      changed();
      el('add').focus();
    });
    el('services').appendChild(node);
    return node;
  }

  function inventory() {
    const imports = el('imports');
    imports.replaceChildren();
    state.imports.forEach(source => {
      const item = document.createElement('details');
      const title = document.createElement('summary');
      title.textContent = [source.type, source.period, source.basis].filter(Boolean).join(' · ');
      item.appendChild(title);
      for (const text of [...source.notes, 'SHA-256 ' + (source.hash || 'unavailable')]) {
        const p = document.createElement('p');
        p.textContent = text;
        item.appendChild(p);
      }
      item.open = source.type !== 'Supplier statement';
      imports.appendChild(item);
    });
  }

  function display(next, modified = false) {
    state = next;
    dirty = modified;
    message();
    set('mode', state.example ? 'Synthetic example · Start blank for your own figures' : 'Private worksheet');
    el('example').hidden = state.example;
    for (const [id, key] of Object.entries(control)) el(id).value = state[key];
    el('confirmed').checked = state.confirmed;
    el('to-supplier').replaceChildren();
    el('services').replaceChildren();
    state.records.forEach(addRow);
    inventory();
    calculate();
    el('workspace').hidden = false;
  }

  const mayReplace = () => !dirty || confirm('Replace the worksheet? Unsaved changes will be lost.');
  for (const [id, key] of Object.entries(control)) {
    el(id).addEventListener('input', () => {
      state[key] = el(id).value;
      changed(id !== 'trigger');
    });
  }
  el('confirmed').addEventListener('change', () => {
    state.confirmed = el('confirmed').checked;
    changed(false);
  });
  el('clear').onclick = () => {
    if (!mayReplace()) return;
    display(review.blank());
    el('period').focus();
  };
  el('example').onclick = () => { if (mayReplace()) display(review.example()); };
  el('add').onclick = () => {
    if (state.records.length >= review.MAX_ROWS) return;
    const row = review.line();
    state.records.push(row);
    const node = addRow(row);
    node.open = true;
    changed();
    node.querySelector('input').focus();
  };

  async function digest(buffer) {
    if (!globalThis.crypto?.subtle) return '';
    const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', buffer));
    return Array.from(bytes, n => n.toString(16).padStart(2, '0')).join('');
  }
  async function read(file, statement) {
    if (reading || !file) return;
    reading = true;
    el('workspace').inert = true;
    el('load').disabled = el('clear').disabled = el('example').disabled = true;
    try {
      if (file.size > 8 * 1024 * 1024) throw new Error('File exceeds 8 MiB. Use a single-month summary.');
      const buffer = await file.arrayBuffer();
      const data = review.parse(new TextDecoder('utf-8', {fatal: true}).decode(buffer));
      const hash = await digest(buffer);
      const next = statement ? review.statement(state, data, hash) : review.open(data, hash);
      if (!statement && !mayReplace()) return;
      display(next, statement);
      el('main-content').focus();
    } catch (error) {
      const problem = error instanceof SyntaxError || error instanceof TypeError ? 'Choose valid UTF-8 JSON.' : error.message;
      message('File not loaded. ' + problem + ' The worksheet is unchanged.');
    } finally {
      reading = false;
      el('workspace').inert = false;
      el('load').disabled = el('clear').disabled = el('example').disabled = false;
    }
  }

  for (const [button, field] of [['load', 'open-file'], ['statement', 'statement-file']]) {
    el(button).onclick = () => el(field).click();
    el(field).onchange = () => {
      const file = el(field).files[0];
      el(field).value = '';
      read(file, button === 'statement');
    };
  }

  function download(name, body, type = 'application/json') {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([body], {type}));
    link.download = (state.example ? 'example-' : '') + 'gramly-' + name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 2000);
  }
  const json = data => JSON.stringify(data, null, 2) + '\n';
  for (const action of ['template', 'letter', 'register']) {
    el(action).onclick = () => {
      try {
        const files = review.requestFiles(state, el('to-supplier').value, catalogue);
        message();
        if (action === 'template') download('statement-template.json', json(files.template));
        if (action === 'letter') download('request.txt', files.letter, 'text/plain;charset=utf-8');
        if (action === 'register') download('private-log.csv', files.log, 'text/csv;charset=utf-8');
      } catch (error) { message(error.message); }
    };
  }
  el('save-json').onclick = () => {
    download('review.json', json(review.snapshot(state)));
    dirty = false;
  };
  el('save-csv').onclick = () => download('review.csv', review.csv(state), 'text/csv;charset=utf-8');
  el('print').onclick = () => window.print();
  let closed = [];
  window.addEventListener('beforeprint', () => {
    closed = Array.from(document.querySelectorAll('#workspace details:not([open])'));
    closed.forEach(node => { node.open = true; });
  });
  window.addEventListener('afterprint', () => closed.forEach(node => { node.open = false; }));

  set('method', review.METHOD);
  const embedded = el('procurement-data');
  if (!embedded) display(review.example());
  else {
    try {
      const text = embedded.textContent;
      const next = review.open(review.parse(text));
      display(next);
      digest(new TextEncoder().encode(text)).then(hash => {
        if (state === next && next.imports.length) {
          next.imports[0].hash = hash;
          next.imports[0].notes.push('Digest of the embedded JSON. The separate summary file has different whitespace.');
          inventory();
        }
      }).catch(() => {});
    } catch (error) {
      display(review.blank());
      message('Embedded summary unavailable. ' + error.message);
    }
  }
})();
