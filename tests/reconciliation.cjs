'use strict';
// Exercise the exact browser code, including both Python-generated input files.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const r = require('../docs/reconciliation.js');
const statement = require('../fixtures/usage/reporting/statement.json');
const catalogue = require('./fixtures/synthetic_supplier_coverage.json');
const {proc, receipts} = r.parse(fs.readFileSync(0, 'utf8'));
const trial = r.example();
const original = JSON.stringify(trial);
const known = r.evaluate(trial);
assert.equal(known.covered_kg, '60');
assert.equal(known.maximum_kg, null);
assert.equal(known.gap_kg, '40');
assert.equal(known.uncovered_tokens, '2000000');
assert.equal(known.break_even_g_per_1000, 20);
assert.equal(known.status, 'needs_evidence');

const issued = (patch = {}, other = {}) => ({
  ...statement, lines: [{...statement.lines[0], ...patch}], ...other
});
const invalid = (patch, line = {}) => {
  const changed = r.example();
  Object.assign(changed, patch);
  Object.assign(changed.records[1], line);
  const result = r.evaluate(changed);
  assert.equal(result.status, 'unresolved');
  assert.equal(result.maximum_kg, null);
  assert.equal(result.break_even_g_per_1000, null);
  assert.ok(result.issues.length);
};
for (const patch of [{confirmed: false}, {invoice_ref: ''}, {period: '2026-13'}, {basis: 'mixed'},
  {component: 'training'}, ...['0', '-1', '1e2', '0.0000001', '1,200', 'Infinity', 2].map(trigger_kg => ({trigger_kg}))]) {
  invalid(patch);
}
for (const patch of [{input_tokens: ''}, {output_tokens: '-1'}, {input_tokens: '9007199254740992'},
  {input_tokens: '0', output_tokens: '0'}, {account: '   '}, {kind: 'overlap'}, {kind: 'included'},
  {kind: 'included', reference: 'missing'}, {kind: 'reported', kg: '1'}, {kind: 'limit'},
  {supplier: ' example CLOUD  ', account: 'account-A ', service: 'Hosted    CHAT'},
  {...statement.lines[0], reference: 'allocation a-11'}]) invalid({}, patch);
const child = r.example();
Object.assign(child.records[1], {kind:'included', reference:'Allocation A-11'});
assert.equal(r.evaluate(child).status, 'below');
assert.equal(r.evaluate(child).maximum_kg, '60');
assert.equal(r.evaluate(child).uncovered_tokens, null);
assert.equal(r.evaluate({...child, trigger_kg:'60'}).status, 'reached');

// A wider statement can cover several services. It supplies neither an
// inference allocation nor an upper limit and cannot be an included parent.
const broader = r.example();
const mixed = {kind:'broader', reference:'Private cloud statement B', estimate_kg:'999'};
Object.assign(broader.records[1], mixed);
assert.deepEqual(r.evaluate(broader), known);
assert.deepEqual(r.suppliers(broader), ['Example API']);
assert.equal(r.evaluate({...broader, trigger_kg:'60'}).status, 'reached');
for (const patch of [{reference:''}, {reference:'  '}, {input_tokens:''}, {output_tokens:''},
    {input_tokens:'0', output_tokens:'0'}]) invalid({}, {...mixed, ...patch});
const unfinished = r.example();
Object.assign(unfinished.records[1], mixed, {reference:''});
assert.match(r.evaluate(r.open(r.snapshot(unfinished))).issues.join(' '), /broader statement/i);
for (const patch of [{kg:'23'}, {issued:'2026-11-12'}, {method:'Cloud v1'}, {maximum_kw:'4'}]) {
  assert.throws(() => r.open({...broader, records:[{...broader.records[1], ...patch}]}), /coverage/);
}
const twoServices = r.open(r.snapshot(broader));
twoServices.records.push({...twoServices.records[1], service:'Second service'});
assert.equal(r.evaluate(twoServices).covered_kg, '60');
assert.equal(r.evaluate(twoServices).break_even_g_per_1000, 10);
assert.equal(r.requestFiles(twoServices, 'Example API').template.lines.length, 2);
twoServices.records[2].kind = 'included';
assert.equal(r.evaluate(twoServices).status, 'unresolved');

const wideSaved = r.snapshot(broader);
assert.equal(wideSaved.method_version, '1.1.0');
assert.deepEqual(r.open(r.parse(JSON.stringify(wideSaved))), broader);
for (const state of [child, trial]) {
  const old = JSON.parse(JSON.stringify({...r.snapshot(state), method_version:'1.0.0'}));
  for (const row of old.records) for (const key of r.powerFields) delete row[key];
  assert.deepEqual(r.evaluate(r.open(old)), r.evaluate(state));
  delete old.method_version;
  assert.deepEqual(r.evaluate(r.open(old)), r.evaluate(state));
}
const inquiry = r.requestFiles(broader, 'Example API');
assert.match(inquiry.letter, /inference share/i);
assert.match(inquiry.letter, /how (it was|you) allocated/i);
assert.doesNotMatch(JSON.stringify(inquiry), /Private cloud statement B|999|1500000|Example Cloud/);
assert.equal(inquiry.template.lines[0].kg, '');
assert.match(inquiry.log, /Text generation/);
const allocated = r.statement(broader, issued({kind:'reported', kg:'35'}));
assert.equal(allocated.confirmed, false);
assert.equal(r.evaluate({...allocated, confirmed:true}).covered_kg, '95');
assert.match(allocated.imports[0].notes.join(' '), /Private cloud statement B/);
assert.equal(r.evaluate({...r.statement(broader, statement), confirmed:true}).maximum_kg, '95');
assert.throws(() => r.statement(broader, issued({replaces:mixed.reference})));
assert.throws(() => r.statement(broader, issued({kind:'broader'})));
assert.deepEqual(r.open(wideSaved), broader);

// Public aliases are for advice only. Requests and returned allocations stay
// scoped to the exact supplier label or the original statement identity.
const publicSupplier = catalogue.suppliers[0];
const api = publicSupplier.services[0];
const advise = (supplier, service = 'Demo API') => r.advice(catalogue, {supplier, service});
for (const label of ['Synthetic Cloud', '  SYNTHETIC    cloud ', 'Test Cloud Co', 'Ｔest cloud CO']) {
  assert.equal(advise(label).supplier, publicSupplier);
  assert.equal(advise(label, ' SYNTHETIC   Inference ').service, api);
}
for (const name of ['Unlisted', 'Cloud', 'Test Cloud', 'Synthetic Cloud Plus', 'Test Cloud Co.', '']) {
  assert.equal(advise(name), null);
}
const otherService = advise('Synthetic Cloud', 'Demo API Suite');
assert.equal(otherService.service, undefined);
assert.deepEqual(otherService.questions, publicSupplier.questions);
assert.deepEqual(r.requestFiles(broader, 'Example API', catalogue), inquiry);
const matched = r.example();
Object.assign(matched.records[1], mixed, {supplier:'Test Cloud Co', service:'Demo API'});
matched.records.push(r.line({supplier:'Synthetic Cloud', account:'private-other', service:'Demo API',
  input_tokens:'1', output_tokens:'0'}));
matched.records.push({...matched.records[1], account:'additional'});
const before = JSON.stringify(matched);
const common = r.requestFiles(matched, 'Test Cloud Co');
const enriched = r.requestFiles(matched, 'Test Cloud Co', catalogue);
assert.deepEqual(common.template, enriched.template);
assert.equal(common.log, enriched.log);
assert.equal(enriched.template.lines.length, 2);
assert.doesNotMatch(enriched.letter, /Private cloud statement B|private-other|999|1500000/);
for (const question of [...publicSupplier.questions, ...api.questions]) {
  assert.equal(enriched.letter.split(question).length, 2);
}
assert.equal(JSON.stringify(matched), before);
assert.throws(() => r.statement(matched, issued({supplier:'Synthetic Cloud', service:'Demo API'})), /Match each/);
for (const kind of ['gap', 'broader', 'reported', 'limit', 'overlap', 'included', 'power']) {
  const state = r.example();
  const row = state.records[1];
  if (kind === 'included') row.reference = state.records[0].reference;
  if (kind === 'broader') Object.assign(row, mixed);
  if (kind === 'reported' || kind === 'limit') Object.assign(row, statement.lines[0]);
  row.kind = kind;
  const result = r.evaluate(state);
  Object.assign(row, {supplier:'Test Cloud Co', service:'Demo API'});
  assert.equal(r.advice(catalogue, row).service, api);
  assert.deepEqual(r.evaluate(state), result);
  assert.deepEqual(r.open({...r.snapshot(state), catalogue}), state);
  assert.doesNotMatch(r.csv(state), /TEST-A|third-party runs/);
}

for (const patch of [{unit:'Wh'}, {period:'2026-12'}, {coverage:'partial'}, {component:'all'},
    {basis:'market'}, {example:false}, {unexpected:5}, {lines:[]}, {lines:[...statement.lines, ...statement.lines]}]) {
  assert.throws(() => r.statement(trial, issued({}, patch)));
}
for (const patch of [{issued:'2026-02-29'}, {reference:'Allocation A-11'}, {method:''}, {kind:'gap'},
    {replaces:'unknown'}, {replaces:0}, {supplier:'Wrong supplier'}, {account:'unknown'},
    {notes:'applies only to some calls'}, {kg:34}, {kg:'-1'}, {kg:'0.0000001'}, {kg:'3e2'}]) {
  assert.throws(() => r.statement(trial, issued(patch)));
}
assert.throws(() => r.statement(trial, issued({}, {lines:[statement.lines[0],{supplier:'invalid'}]})));
assert.equal(JSON.stringify(trial), original);
const limit = r.statement(trial, statement, 'a'.repeat(64));
assert.equal(limit.confirmed, false);
assert.equal(r.evaluate(limit).status, 'unresolved');
limit.confirmed = true;
assert.equal(r.evaluate(limit).status, 'below_with_limits');
assert.equal(r.evaluate(limit).maximum_kg, '95');
for (const trigger_kg of ['95','94.999999']) {
  assert.equal(r.evaluate({...limit, trigger_kg}).status, 'limit_reaches');
}
assert.equal(r.evaluate({...limit, trigger_kg:'95.000001'}).status, 'below_with_limits');
assert.equal(r.evaluate({...limit, basis:'market'}).status, 'unresolved');
assert.equal(r.evaluate({...limit, period:'2026-10'}).status, 'unresolved');
assert.throws(() => r.statement(limit, statement), /Duplicate/);
assert.throws(() => r.statement(limit, issued({reference:'new'})), /correct/);
const corrected = r.statement(limit, issued({reference:'new', kg:'41', kind:'reported', replaces:statement.lines[0].reference}));
assert.equal(corrected.confirmed, false);
assert.equal(corrected.imports.length, 2);
assert.ok(corrected.imports[1].notes.some(text => text.includes('35 kg')));
assert.equal(r.evaluate({...corrected, confirmed:true}).covered_kg, '101');
assert.equal(r.evaluate({...corrected, confirmed:true}).status, 'reached');
assert.equal(r.evaluate(limit).maximum_kg, '95');
const linked = r.statement(child, issued({supplier:'Example Cloud', account:'account-a', service:'Hosted chat',
  reference:'revision', replaces:'Allocation A-11', kind:'reported', kg:'59'}));
assert.equal(linked.records[1].reference, 'revision');
assert.equal(r.evaluate({...linked, confirmed:true}).covered_kg, '59');
const blank = r.statement(r.blank(), statement);
assert.equal(blank.example, true);
const capped = r.evaluate({...blank, invoice_ref:'bill', confirmed:true, trigger_kg:'36'});
assert.equal(capped.status,'below_with_limits');
assert.equal(capped.break_even_g_per_1000,null);
// A cap must cover the full deployment and be rounded outwards, never down.
const deployment = r.example();
const power = deployment.records[1];
Object.assign(power, {kind:'power', power_scope:'it', maximum_kw:'1', hours:'50', maximum_pue:'1.4',
  maximum_g_per_kwh:'500', reference:'limit record B', method:'test limits v1', issued:'2026-12-05'});
assert.equal(r.evaluate(deployment).rows[1].deployment_limit_kg, '35');
assert.equal(r.evaluate(deployment).maximum_kg, '95');
assert.equal(r.evaluate(deployment).status, 'below_with_limits');
assert.equal(r.evaluate(r.open(r.snapshot(deployment))).maximum_kg, '95');
assert.equal(r.evaluate({...deployment,basis:'market'}).status, 'unresolved');
assert.throws(() => r.statement(deployment, issued({reference:'limit record B'})), /Duplicate/);
for (const patch of [{power_scope:'gpu'}, {power_scope:'facility'}, {maximum_kw:''}, {maximum_kw:'-1'},
    {hours:''}, {hours:'0'}, {maximum_pue:'0.99'}, {maximum_g_per_kwh:''},
    {method:''}, {reference:'Allocation A-11'}, {issued:'bad'}]) {
  invalid({}, {...power, ...patch});
}
Object.assign(power, {power_scope:'facility', maximum_pue:''});
assert.equal(r.evaluate(deployment).rows[1].deployment_limit_kg, '25');
assert.equal(r.evaluate(deployment).maximum_kg, '85');
Object.assign(power, {maximum_kw:'0.000001', hours:'0.000001', maximum_g_per_kwh:'0.000001'});
assert.equal(r.evaluate(deployment).rows[1].deployment_limit_kg, '0.000001');
assert.equal(r.evaluate({...deployment,trigger_kg:'60.000001'}).status,'limit_reaches');
assert.throws(() => r.open({...deployment, records:[{...power, kind:'gap'}]}), /coverage/);
assert.throws(() => r.statement(trial, issued({kind:'power'})), /statement/);
const exact = r.statement(trial, issued({kind:'reported',kg:'0.2'}));
Object.assign(exact, {confirmed:true,trigger_kg:'0.3'});
exact.records[0].kg='0.1';
assert.equal(r.evaluate(exact).status, 'reached');
assert.equal(r.evaluate(exact).covered_kg, '0.3');
assert.equal(r.evaluate({...exact,trigger_kg:'0.300001'}).status, 'below');
const saved = r.snapshot(limit);
saved.result.maximum_kg = '0';
assert.equal(r.evaluate(r.open(saved)).maximum_kg, '95');
assert.throws(() => r.open({...saved, method_version:'0.9.0'}), /another method/);
assert.throws(() => r.open({...saved, records:[{...saved.records[0],prompt:'private'}]}));
assert.throws(() => r.open({...saved, imports:[{...saved.imports[0],hash:'??'}]}));
assert.throws(() => r.open({...saved, records:Array(501).fill(trial.records[0])}));
assert.throws(() => r.open(statement), /Add statement/);
assert.throws(() => r.parse('{"kg":"0","\\u006bg":"23"}'), /Duplicate/);
assert.throws(() => r.parse('{"lines":[{"kg":"1","kg":"0"}]}'), /Duplicate/);
assert.deepEqual(r.parse('{"x":[{"k":"{}"},{"k":"}"}]}'),{x:[{k:'{}'},{k:'}'}]});

const usage = r.open(proc, 'c'.repeat(64));
assert.equal(usage.period, '2026-11');
assert.equal(usage.records.length, 2);
assert.equal(usage.records.reduce((n,line) => n+Number(line.input_tokens),0),48000);
assert.equal(usage.records.reduce((n,line) => n+Number(line.output_tokens),0),1200);
assert.ok(usage.imports[0].notes.some(text => text.includes('1 duplicate')));
assert.equal(r.evaluate(usage).status, 'unresolved');
assert.ok(usage.records.every(line => !line.account && !line.service && line.kind === 'gap'));
assert.throws(() => r.requestFiles(usage, usage.records[0].supplier), /account alias/);
assert.deepEqual(r.suppliers(trial), ['Example API']);
assert.deepEqual(r.suppliers(limit), []);
const request = r.example();
request.trigger_kg = '123456.789';
request.records.push(r.line({supplier:'Other Co',account:'other-secret',service:'API'}));
request.records.push(r.line({supplier:'Example API',account:'@extra',service:'2nd service'}));
assert.deepEqual(r.suppliers(request), ['Example API', 'Other Co']);
const files = r.requestFiles(request, 'Example API');
assert.equal(files.template.lines.length, 2);
assert.match(files.letter, /SYNTHETIC EXAMPLE/);
assert.match(files.log, /"draft"/);
assert.match(files.log, /"'@extra"/);
assert.doesNotMatch(JSON.stringify(files), /123456\.789|other-secret|Example Cloud|account-a|1500000|Allocation A-11|Synthetic invoice/);
assert.throws(() => r.requestFiles(request, 'No match'));
assert.throws(() => r.requestFiles({...request, period:''}, 'Example API'));
assert.throws(() => r.requestFiles({...request, records:request.records.concat(request.records[1])}, 'Example API'));
assert.throws(() => r.open({...proc,reporting_period:{first:'2026-10-31',last:'2026-11-02'}}), /single month/);
assert.throws(() => r.open({...proc,usage_coverage:{...proc.usage_coverage,date_precision:'week'}}), /share/);
assert.throws(() => r.open({...proc,usage_coverage:{...proc.usage_coverage,estimation_failures:1}}), /reconcile/);
assert.throws(() => r.open({...proc,usage_coverage:null}), /coverage/);
assert.throws(() => r.open({...proc,totals:{...proc.totals,output_tokens:0}}), /token totals/);
const legacy = r.open({...proc,schema_version:'1.3.0',usage_coverage:null,
  by_provider:proc.by_provider.map(row => ({...row,prompt_tokens:null,output_tokens:null}))});
assert.equal(legacy.records[0].input_tokens,'');
assert.match(legacy.imports[0].notes.join(' '),/Older export/);
const local = r.open(receipts);
assert.equal(local.records.length,1);
assert.equal(local.records[0].input_tokens,'500');
assert.equal(local.records[0].output_tokens,'100');
assert.equal(local.records[0].kg,'');
assert.ok(local.imports[0].notes.some(text => text.includes('missing cache')));
assert.throws(() => r.open({...receipts, services:[...receipts.services,{...receipts.services[0],period:'2025-01'}]}));
assert.throws(() => r.open({...receipts,attempts:3}), /totals/);
assert.throws(() => r.open({...receipts,services:[{...receipts.services[0],output_tokens:-1}]}));
const csv = r.example();
csv.invoice_ref = ' =SUM(1,2)';
csv.records[0].supplier = '@supplier"';
csv.records[1].service = '+value';
Object.assign(csv.records[1], {kind:'broader', reference:' =HYPERLINK("example",1)'});
process.stdout.write(r.csv(csv));
