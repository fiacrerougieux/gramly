// One implementation for the site and the standalone procurement worksheet.
// Amounts are decimal kg strings in files and exact integer mg in comparisons.
const InferenceReview = (() => {
  'use strict';
  const VERSION = 'gramly.review.v1';
  const METHOD = '1.1.0';
  const COMPONENT = 'inference_electricity';
  const SCALE = 1000000n;
  const MAX_ROWS = 500;
  const powerFields = ['power_scope', 'maximum_kw', 'hours', 'maximum_pue', 'maximum_g_per_kwh'];
  const fields = ['supplier', 'account', 'service', 'input_tokens', 'output_tokens',
                  'estimate_kg', 'kind', 'kg', 'reference', 'issued', 'method', ...powerFields];
  const kinds = {
    reported: 'Supplier allocation', gap: 'No supplier figure', broader: 'Inside a broader total',
    limit: 'Documented upper limit',
    power: 'Limit from deployment power',
    included: 'Included in another line', overlap: 'Possible overlap'
  };
  function requireThat(ok, message) {
    if (!ok) throw new Error(message);
  }
  function parse(text) {
    // JSON.parse accepts repeated properties and loses the earlier value.
    // Check object keys (including escaped names) on the syntax-checked input.
    const value = JSON.parse(text);
    const objects = [];
    for (const match of text.matchAll(/"(?:[^"\\]|\\.)*"\s*:?|[{}]/g)) {
      const token = match[0];
      if (token === '{') objects.push(new Set());
      else if (token === '}') objects.pop();
      else if (token.endsWith(':')) {
        const key = JSON.parse(token.slice(0, -1));
        const seen = objects.at(-1);
        requireThat(!seen.has(key), 'Duplicate JSON property.');
        seen.add(key);
      }
    }
    return value;
  }
  function line(values = {}) {
    return Object.fromEntries(fields.map(k => [k, values[k] ?? (k === 'kind' ? 'gap' : '')]));
  }
  function blank() {
    return {schema: VERSION, period: '', basis: 'location', component: COMPONENT, trigger_kg: '',
      invoice_ref: '', confirmed: false, example: false, records: [], imports: []};
  }
  function example() {
    const a = line({supplier: 'Example Cloud', account: 'account-a', service: 'Hosted chat',
      input_tokens: '3000000', output_tokens: '1000000', kind: 'reported', kg: '60',
      estimate_kg: '8', reference: 'Allocation A-11', issued: '2026-12-04', method: 'Account allocation v2'});
    const b = line({supplier: 'Example API', account: 'account-b', service: 'Text generation',
      input_tokens: '1500000', output_tokens: '500000'});
    return {...blank(), example: true, period: '2026-11', trigger_kg: '100',
      invoice_ref: 'Synthetic invoice register, November', confirmed: true, records: [a, b]};
  }

  function amount(text) {
    if (typeof text !== 'string' || !/^\d{1,12}(\.\d{1,6})?$/.test(text)) return null;
    const [whole, part = ''] = text.split('.');
    return BigInt(whole) * SCALE + BigInt(part.padEnd(6, '0'));
  }
  function kg(mg) {
    if (mg === null) return null;
    const part = (mg % SCALE).toString().padStart(6, '0').replace(/0+$/, '');
    return String(mg / SCALE) + (part ? '.' + part : '');
  }
  const count = s => typeof s === 'string' && /^\d{1,16}$/.test(s) && Number.isSafeInteger(Number(s)) ? BigInt(s) : null;
  const month = s => typeof s === 'string' && /^[1-9]\d{3}-(0[1-9]|1[0-2])$/.test(s);
  const date = s => typeof s === 'string' && /^[1-9]\d{3}-\d\d-\d\d$/.test(s) &&
    Number.isFinite(Date.parse(s)) && new Date(s).toISOString().slice(0, 10) === s;
  const validText = s => typeof s === 'string' && s.length <= 200 && !/[\u0000-\u001F\u007F]/.test(s);
  const present = s => validText(s) && s.trim().length > 0;
  const code = s => s.normalize('NFKC').trim().toLowerCase().replace(/\s+/g, ' ');
  const identity = row => JSON.stringify([row.supplier, row.account, row.service].map(code));
  const hasKey = r => [r.supplier, r.account, r.service].every(present);
  const hasAmount = r => r.kind === 'reported' || r.kind === 'limit';
  // A broader statement identifies where the service may already be counted.
  // It gives no separate inference amount, limit or counted parent line.
  const needsAllocation = r => r.kind === 'gap' || r.kind === 'broader';
  const basisOK = basis => ['location', 'market'].includes(basis);
  const keysOK = (object, allowed) => Object.keys(object).every(k => allowed.includes(k));

  function deploymentLimit(row, basis) {
    // All four inputs are fixed-point at 10^6. Round the resulting maximum UP to mg.
    const maximum = amount(row.maximum_kw);
    const hours = amount(row.hours);
    const factor = amount(row.maximum_g_per_kwh);
    const pue = row.power_scope === 'facility' ? SCALE : amount(row.maximum_pue);
    if (basis !== 'location') return {issue: 'Deployment limits require a location-based review.'};
    if (!['it', 'facility'].includes(row.power_scope)) return {issue: 'Identify an all-IT or facility power cap.'};
    if (row.power_scope === 'facility' && row.maximum_pue !== '') return {issue: 'Facility power already includes overhead.'};
    if (!maximum || !hours || !factor || !pue || pue < SCALE) {
      return {issue: 'Give positive documented limits for all inputs. A maximum PUE must be at least one.'};
    }
    const divisor = 1000n * SCALE ** 3n;
    return {mg: (maximum * hours * factor * pue + divisor - 1n) / divisor};
  }
  function evidenceIssue(row) {
    if (row.kind !== 'power' && amount(row.kg) === null) return 'Enter a nonnegative amount in kg, up to six decimal places.';
    if (!present(row.method) || !present(row.reference)) return 'Give the source line and method or version.';
    if (!date(row.issued)) return 'Give a valid issue date for the evidence.';
    return '';
  }

  function evaluate(state) {
    const issues = [];
    const services = new Set();
    const evidence = new Set();
    const parents = new Set();
    let allocated = 0n, limits = 0n, tokens = 0n, gaps = 0, bounded = 0;
    let unknownTokens = false;
    const trigger = amount(state.trigger_kg);
    if (!month(state.period)) issues.push('Select one billing month.');
    if (!basisOK(state.basis) || state.component !== COMPONENT) issues.push('Use one electricity accounting basis.');
    if (!trigger) issues.push('Set a positive review trigger in kg, up to six decimal places.');
    if (!state.records.length) issues.push('Add at least one service.');
    for (const source of state.imports) {
      if (source.period && source.period !== state.period) issues.push('Imported records belong to another month.');
      if (source.basis && source.basis !== state.basis) issues.push('Supplier evidence uses another accounting basis.');
    }
    const rows = state.records.map((r, i) => {
      const problems = [];
      if (!hasKey(r)) problems.push('Enter the supplier, account alias and service.');
      else if (services.has(identity(r))) problems.push('Duplicate service. Combine the activity or resolve the overlap.');
      services.add(identity(r));
      if (!Object.hasOwn(kinds, r.kind)) problems.push('Choose a coverage status.');
      if (r.kind === 'overlap') problems.push('Resolve possible overlap before adding this line.');
      if (r.kind === 'broader' && !present(r.reference)) problems.push('Give the broader statement reference.');
      if (r.estimate_kg !== '' && amount(r.estimate_kg) === null) problems.push('Check the modelled cross-check amount.');
      const cap = r.kind === 'power' ? deploymentLimit(r, state.basis) : null;
      if (cap?.issue) problems.push(cap.issue);
      if (hasAmount(r) || cap) {
        const invalid = evidenceIssue(r);
        if (invalid) problems.push(invalid);
        const ref = code(r.reference);
        if (ref && evidence.has(ref)) problems.push('This source line is already counted. Use a distinct line reference.');
        evidence.add(ref);
        if (r.kind === 'reported') {
          allocated += amount(r.kg) ?? 0n;
          parents.add(ref);
        } else {
          limits += (cap ? cap.mg : amount(r.kg)) ?? 0n;
          bounded++;
        }
      }
      const input = count(r.input_tokens), output = count(r.output_tokens);
      if ((r.input_tokens !== '' && input === null) || (r.output_tokens !== '' && output === null)) {
        problems.push('Token counts must be nonnegative whole numbers.');
      }
      if (needsAllocation(r) || r.kind === 'limit' || cap) {
        gaps++;
        if (input === null || output === null || input + output === 0n) {
          unknownTokens = true;
          if (needsAllocation(r)) problems.push('Enter both token counts for the uncovered use, including observed zeroes.');
        } else tokens += input + output;
      }
      return {index: i, problems, deployment_limit_kg: cap?.mg && !problems.length ? kg(cap.mg) : null};
    });
    for (const {index, problems} of rows) {
      const row = state.records[index];
      if (row.kind === 'included' && (!present(row.reference) || !parents.has(code(row.reference)))) {
        problems.push('Point to a counted supplier allocation by its source line reference.');
      }
      for (const msg of problems) issues.push('Line ' + (index + 1) + '. ' + msg);
    }
    const invalid = issues.length > 0;
    if (!present(state.invoice_ref) || state.confirmed !== true) {
      issues.push('Check the invoices and confirm complete, non-overlapping coverage.');
    }
    const ready = issues.length === 0;
    const remaining = ready ? (trigger > allocated ? trigger - allocated : 0n) : null;
    const upper = ready && bounded === gaps ? allocated + limits : null;
    const perThousand = remaining !== null && remaining > 0n && tokens > 0n && !unknownTokens ?
      Number(remaining) / Number(tokens) : null;
    let status = 'unresolved';
    if (ready) {
      if (allocated >= trigger) status = 'reached';
      else if (upper !== null && upper < trigger) status = bounded ? 'below_with_limits' : 'below';
      else if (upper !== null) status = 'limit_reaches';
      else status = 'needs_evidence';
    }
    return {status, issues, rows, gaps, bounded, covered_kg: invalid ? null : kg(allocated),
      maximum_kg: kg(upper), gap_kg: kg(remaining),
      uncovered_tokens: ready && !unknownTokens && gaps ? String(tokens) : null,
      break_even_g_per_1000: perThousand};
  }

  const asCounter = n => Number.isSafeInteger(n) && n >= 0;
  const tokensText = n => n == null ? '' : asCounter(n) ? String(n) : null;
  const linesOK = arr => Array.isArray(arr) && arr.length > 0 && arr.length <= MAX_ROWS;
  const trace = (type, hash, period, basis, notes) => ({type, hash, period, basis, notes});
  const validHash = s => s === '' || (typeof s === 'string' && /^[0-9a-f]{64}$/.test(s));
  function validateLine(row) {
    requireThat(row && keysOK(row, fields) && fields.every(k => validText(row[k]) ||
      (row.kind !== 'power' && powerFields.includes(k) && !Object.hasOwn(row, k))) &&
      Object.hasOwn(kinds, row.kind), 'A service row has an invalid field or status.');
    requireThat((row.kind === 'power' || !powerFields.some(k => row[k])) &&
      (hasAmount(row) || !row.kg) && (hasAmount(row) || row.kind === 'power' || (!row.issued && !row.method)) &&
      (!['overlap', 'gap'].includes(row.kind) || !row.reference), 'Evidence fields do not match service coverage.');
    return line(row);
  }
  function checkImports(arr) {
    requireThat(Array.isArray(arr) && arr.length <= MAX_ROWS, 'Invalid evidence inventory.');
    return arr.map(item => {
      requireThat(item && ['Usage export', 'Receipt summary', 'Supplier statement'].includes(item.type) &&
        month(item.period) && (item.type === 'Supplier statement' ? basisOK(item.basis) : item.basis === '') &&
        validHash(item.hash) && Array.isArray(item.notes) && item.notes.length <= MAX_ROWS + 1 &&
        item.notes.every(note => typeof note === 'string' && note.length <= 500 &&
          !/[\u0000-\u001F\u007F]/.test(note)), 'Invalid evidence inventory entry.');
      return trace(item.type, item.hash, item.period, item.basis, item.notes.slice());
    });
  }
  function fromReview(data) {
    requireThat(!Object.hasOwn(data, 'method_version') || ['1.0.0', METHOD].includes(data.method_version),
      'This review uses another method version. Reopen it with the original worksheet.');
    requireThat(data.component === COMPONENT && basisOK(data.basis) &&
      [data.trigger_kg, data.period, data.invoice_ref].every(validText) &&
      typeof data.example === 'boolean' && typeof data.confirmed === 'boolean' &&
      Array.isArray(data.records) && data.records.length <= MAX_ROWS, 'Invalid saved review.');
    return {...blank(), trigger_kg: data.trigger_kg, basis: data.basis, period: data.period,
      invoice_ref: data.invoice_ref, confirmed: data.confirmed, example: data.example,
      records: data.records.map(validateLine), imports: checkImports(data.imports)};
  }

  function fromProcurement(data, hash) {
    requireThat(data.is_modelled === true && ['1.3.0', '1.4.0'].includes(data.schema_version) &&
      linesOK(data.by_provider) && data.totals && asCounter(data.totals.calls), 'Use a Gramly procurement summary with estimated calls.');
    const {first, last} = data.reporting_period || {};
    requireThat(date(first) && date(last) && first <= last && first.slice(0, 7) === last.slice(0, 7),
      'Use a single month. Re-export with --since and --until, with dates for each call.');
    const period = first.slice(0, 7);
    const cover = data.usage_coverage;
    const notes = [first + ' to ' + last + ' in the activity export. Invoice coverage unknown.'];
    if (cover) {
      requireThat(cover.date_precision === 'day', 'Export without --share so the billing month can be checked.');
      requireThat(Array.isArray(cover.sources) && cover.sources.every(s => s &&
        ['calls','duplicate_records','skipped_records','missing_cache'].every(k => asCounter(s[k]))) &&
        ['estimated_calls','estimation_failures','undated_calls','excluded_tokens','cross_file_duplicates'].every(k => asCounter(cover[k])),
        'The usage coverage record is incomplete.');
      const total = key => cover.sources.reduce((sum, s) => sum + s[key], 0);
      requireThat(cover.estimated_calls === data.totals.calls &&
        total('calls') === cover.estimated_calls + cover.estimation_failures, 'Activity counts do not reconcile.');
      notes.push(cover.estimated_calls + ' estimated calls, ' + total('missing_cache') + ' missing cache counts, ' +
        cover.excluded_tokens + ' excluded tokens, ' + cover.estimation_failures + ' failed estimates, ' + cover.undated_calls + ' undated calls.');
      notes.push(total('duplicate_records') + ' duplicate and ' + total('skipped_records') + ' skipped records across the input files. ' +
        cover.cross_file_duplicates + ' cross-file duplicates.');
    } else {
      requireThat(data.schema_version === '1.3.0', 'Missing usage coverage.');
      notes.push('Older export. Check all dates, coverage, cache counts and token splits against the invoice.');
    }
    const version = data.provenance?.version;
    if (present(version?.method_key)) notes.push('Estimator method ' + version.method_key);
    const records = data.by_provider.map(row => {
      requireThat(row && present(row.provider) && asCounter(row.calls) && Number.isFinite(row.usage_co2e_kg_mid)
        && row.usage_co2e_kg_mid >= 0, 'Invalid provider totals.');
      const input = tokensText(row.prompt_tokens), output = tokensText(row.output_tokens);
      requireThat(input !== null && output !== null, 'Invalid provider token counts.');
      return validateLine(line({supplier: row.provider, input_tokens: input, output_tokens: output,
        estimate_kg: row.usage_co2e_kg_mid.toFixed(6)}));
    });
    requireThat(data.by_provider.reduce((n, r) => n + r.calls, 0) === data.totals.calls, 'Provider call totals disagree.');
    for (const key of ['prompt_tokens', 'output_tokens']) {
      if (data.by_provider.every(r => r[key] != null)) {
        requireThat(asCounter(data.totals[key]) && data.by_provider.reduce((n, r) => n + r[key], 0) === data.totals[key],
          'Provider token totals disagree.');
      }
    }
    return {...blank(), period, records, imports: checkImports([trace('Usage export', hash, period, '', notes)])};
  }

  function fromReceipts(data, hash) {
    requireThat(linesOK(data.services) && ['attempts','receipts','corrections','missing_energy','incomplete_placement'].every(
      k => asCounter(data[k])) && data.receipts <= data.attempts, 'Invalid receipt summary.');
    const period = data.services[0]?.period;
    requireThat(month(period) && data.services.every(r => r && r.period === period),
      'Use a receipt summary for one UTC billing month.');
    const notes = [data.attempts + ' attempts, ' + data.receipts + ' receipts, ' + data.corrections + ' corrections.',
      data.missing_energy + ' without energy and ' + data.incomplete_placement +
      ' without complete placement. Electricity stays separate from supplier kg.'];
    const records = data.services.map(row => {
      const input = tokensText(row.input_tokens), output = tokensText(row.output_tokens);
      requireThat(hasKey(row) && input !== null && output !== null && asCounter(row.attempts) && asCounter(row.receipts)
        && row.receipts <= row.attempts && asCounter(row.missing_cache), 'Invalid receipt service line.');
      return line({supplier: row.supplier, account: row.account, service: row.service, input_tokens: input, output_tokens: output});
    });
    for (const key of ['attempts', 'receipts']) {
      requireThat(data.services.reduce((n, row) => n + row[key], 0) === data[key], 'Service totals disagree.');
    }
    notes.push(data.services.reduce((n, row) => n + row.missing_cache, 0) + ' attempts with missing cache counters.');
    for (const key of ['activity', 'receipts']) {
      const digest = data.sha256?.[key];
      if (digest && validHash(digest)) notes.push(key + ' SHA-256 ' + digest);
    }
    return {...blank(), period, records, imports: checkImports([trace('Receipt summary', hash, period, '', notes)])};
  }

  function open(data, hash = '') {
    requireThat(data && typeof data === 'object' && validHash(hash), 'Choose a JSON file.');
    if (data.schema === VERSION) return fromReview(data);
    if (data.schema === 'gramly.receipt-summary.v1') return fromReceipts(data, hash);
    if (data.schema === 'gramly.statement.v1') throw new Error('Use “Add statement” for supplier lines.');
    if (data.is_modelled === true) return fromProcurement(data, hash);
    throw new Error('Open a procurement summary, receipt summary or saved review in JSON format.');
  }

  function statement(state, data, hash = '') {
    requireThat(data?.schema === 'gramly.statement.v1' && linesOK(data.lines) && validHash(hash) &&
      keysOK(data, ['schema','unit','component','basis','coverage','period','example','lines']),
      'Choose a Gramly statement with one or more lines.');
    requireThat(data.coverage === 'whole_service', 'Split partial coverage into disjoint services before importing.');
    requireThat(data.unit === 'kgCO2e' && data.component === COMPONENT && basisOK(data.basis),
      'The statement must cover inference electricity in kg CO2e on a single basis.');
    requireThat(month(data.period) && (!state.period || state.period === data.period), 'Billing months differ.');
    requireThat(state.basis === data.basis, 'Accounting bases differ. Keep market and location figures separate.');
    requireThat(!state.example || data.example === true, 'Start a fresh worksheet before adding real data.');
    requireThat(typeof data.example === 'boolean' && (state.records.length === 0 || state.example === data.example),
      'Do not combine example and private records.');
    const next = fromReview(state);
    const keys = new Set();
    const refs = new Set(next.records.filter(r => hasAmount(r) || r.kind === 'power')
      .map(r => code(r.reference)).filter(Boolean));
    const notes = [data.lines.length + ' statement lines. Preserve the source and any earlier versions.'];
    next.period = data.period;
    next.example = data.example;
    for (const item of data.lines) {
      requireThat(item && keysOK(item, ['supplier','account','service','kind','kg','issued','method','reference','replaces']) &&
        hasKey(item) && hasAmount(item) && (!Object.hasOwn(item, 'replaces') || present(item.replaces)) &&
        [item.kg, item.issued, item.method, item.reference].every(present), 'Incomplete statement line.');
      const issue = evidenceIssue(item);
      requireThat(!issue, issue);
      const key = identity(item), ref = code(item.reference);
      requireThat(!keys.has(key) && !refs.has(ref), 'Duplicate service or source line. Check for double counting.');
      keys.add(key);
      refs.add(ref);
      const matches = next.records.filter(row => identity(row) === key);
      requireThat(matches.length === 1 || state.records.length === 0,
        'Match each line to exactly one supplier, account and service. Fill the missing aliases first.');
      const old = matches[0] || line({supplier: item.supplier, account: item.account, service: item.service});
      if (hasAmount(old)) {
        requireThat(present(item.replaces) && code(item.replaces) === code(old.reference),
          'To correct a figure, give a new reference and identify the source line it replaces.');
        notes.push('Replaced ' + old.reference + ' (' + old.kg + ' kg) with ' + item.reference + '.');
        for (const linked of next.records) {
          if (linked.kind === 'included' && code(linked.reference) === code(old.reference)) {
            linked.reference = item.reference;
          }
        }
      } else {
        requireThat(needsAllocation(old) && !item.replaces, 'Resolve overlaps or check the earlier statement first.');
        if (old.kind === 'broader') {
          requireThat(present(old.reference), 'Give the broader statement reference before adding this line.');
          notes.push('Source line ' + item.reference + ' relates to broader statement ' + old.reference +
            '. Check the account footprint for overlap.');
        }
      }
      Object.assign(old, {kind: item.kind, kg: item.kg, reference: item.reference,
        method: item.method, issued: item.issued});
      if (!matches.length) next.records.push(old);
    }
    next.imports.push(trace('Supplier statement', hash, data.period, data.basis, notes));
    next.confirmed = false;
    return fromReview(next);
  }

  function snapshot(state) {
    return {...state, method_version: METHOD, saved_utc: new Date().toISOString(),
      result: evaluate(state), limitations: [
        'Internal review of purchased inference electricity only. No assurance or materiality determination.',
        'Estimates are cross-checks. Limits are inputs supplied by the user. Break-even intensity is not a factor.'
      ]};
  }
  function cell(value) {
    let s = String(value ?? '');
    if (/^\s*[=+\-@]|^[\t\r\n]/.test(s)) s = "'" + s;
    return '"' + s.replaceAll('"', '""') + '"';
  }
  function suppliers(state) {
    return [...new Set(state.records.filter(row => needsAllocation(row) && present(row.supplier))
      .map(row => row.supplier))];
  }
  // Only public guidance and request text use the catalogue. Keep statement
  // matching, invoice identities and all calculations independent of aliases.
  function advice(catalogue, row) {
    if (!catalogue) return null;
    function match(records, label) {
      const key = code(label);
      return records.find(record => [record.name, ...record.aliases].some(name => code(name) === key));
    }
    const supplier = match(catalogue.suppliers, row.supplier);
    if (!supplier) return null;
    const service = match(supplier.services, row.service);
    const questions = [...supplier.questions];
    if (service) {
      for (const question of service.questions) questions.push(service.name + ' · ' + question);
    }
    return {supplier, service, questions};
  }
  function requestFiles(state, supplier, catalogue) {
    // Export one exact supplier label at a time. Do not copy invoice, usage or trigger data.
    requireThat(month(state.period) && basisOK(state.basis) && state.component === COMPONENT,
      'Choose a billing month and electricity basis first.');
    const rows = state.records.filter(row => needsAllocation(row) && row.supplier === supplier);
    requireThat(rows.length && rows.every(hasKey), 'Choose one supplier and give its lines an account alias and service.');
    const unique = new Set(state.records.map(identity));
    requireThat(unique.size === state.records.length, 'Resolve duplicate services before preparing a request.');
    const questions = new Set(rows.flatMap(row => advice(catalogue, row)?.questions ?? []));
    const template = {
      schema: 'gramly.statement.v1', example: state.example, unit: 'kgCO2e',
      period: state.period, component: state.component, basis: state.basis, coverage: 'whole_service',
      lines: rows.map(({supplier, account, service}) => ({supplier, account, service,
        kind: 'reported', kg: '', reference: '', issued: '', method: ''}))
    };
    const letter = [
      ...(state.example ? ['SYNTHETIC EXAMPLE. DO NOT SEND.', ''] : []),
      'Request for inference electricity evidence, ' + state.period,
      '', 'Dear ' + supplier + ' team,', '',
      'Please confirm the billing time zone and whether your existing account totals already include the services below.',
      ...rows.map(row => '- ' + row.account + ' / ' + row.service + (row.kind === 'broader' ?
        '. Please identify the inference share of the broader total and explain how it was allocated.' : '')), '',
      'For each line, please provide the ' + state.basis + '-based kg CO2e allocated to inference electricity for the month. Identify any missing activity, facility overhead or excluded components. Separate training and equipment manufacture. Please flag any reseller or account overlap.',
      '',
      'Please include the issue date, unique statement line, method version, electricity factors and sources, meter boundary and how you treat shared capacity, idle time, retries and failover. Identify any previous line you are correcting.',
      '',
      ...(questions.size ? [...Array.from(questions, question => '- ' + question), ''] : []),
      'If only part of a service is covered, describe the split before completing the template. If a field is unavailable, please say which field, why, and whether you can provide it under confidentiality. Leave unknowns unfilled. A reply will be kept private unless separately agreed.',
      '', 'Thank you.', ''
    ].join('\n');
    const log = [['example','period','basis','supplier','account','service','requested_on','reply_due',
      'status','response_or_cutoff','evidence_reference','confirmed_private_fields','permission_to_publish'],
      ...rows.map(row => [state.example, state.period, state.basis, supplier, row.account, row.service,
        '', '', 'draft', '', '', '', 'no'])];
    return {template, letter, log: encodeCSV(log)};
  }
  const encodeCSV = rows => rows.map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
  function csv(state) {
    const out = evaluate(state);
    const common = [METHOD, state.example, state.period, state.basis, COMPONENT, state.invoice_ref, state.confirmed];
    const totals = ['trigger_kg','covered_kg','maximum_kg','gap_kg','uncovered_tokens','break_even_g_per_1000'];
    const lines = [['row','method_version','example','period','basis','component','invoice_ref','confirmed',
      ...fields, 'deployment_limit_kg', ...totals, 'status', 'issues']];
    state.records.forEach((r, i) => lines.push(['service', ...common, ...fields.map(k => r[k]),
      out.rows[i].deployment_limit_kg, ...totals.map(() => ''), '', out.rows[i].problems.join(' ')]));
    lines.push(['result', ...common, ...fields.map(() => ''), '', state.trigger_kg, ...totals.slice(1).map(k => out[k]),
      out.status, out.issues.join(' ')]);
    return encodeCSV(lines);
  }
  return {METHOD, VERSION, MAX_ROWS, fields, powerFields, kinds, line, blank, example, evaluate, parse, open, statement,
    suppliers, advice, requestFiles, snapshot, csv};
})();
if (typeof module !== 'undefined' && module.exports) module.exports = InferenceReview;
