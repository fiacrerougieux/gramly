// Draws docs/inside.html. Every number arrives in #inside-data, worked out by scripts/inside_model.py.
(() => {
  const data = JSON.parse(document.getElementById('inside-data').textContent);
  const $ = id => document.getElementById(id);
  const PARTS = [
    ['weights', 'use', 'Reading weights', 'Shared by everyone being served'],
    ['maths', 'maths', 'Maths and the rest', 'What is left in our fit'],
    ['extra', 'extra', 'Unexplained', 'Extra energy that expert models use'],
    ['cache', 'cache', 'Reading notes', 'Yours alone, grows with the conversation'],
  ];
  const num = v => v.toLocaleString('en', v >= 100 ? {maximumFractionDigits: 0} : {maximumSignificantDigits: 2});
  const gb = v => v >= 1000 ? `${num(v / 1000)} TB` : v >= 1 ? `${num(v)} GB` : `${num(v * 1000)} MB`;
  const people = n => n === 1 ? '1 person' : `${n} people`;
  const pct = v => v > 0 && v < .01 ? 'under 1%' : `${Math.round(v * 100)}%`;
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const energy = (m, c, u) => {
    const parts = {weights: m.users[u].weights, maths: m.maths, extra: m.users[u].extra, cache: m.contexts[c].cache};
    return {parts, total: Object.values(parts).reduce((a, b) => a + b, 0)};
  };
  // Flex items only fill the bar when their shares add up to 1 or more.
  const grow = (sum, key) => sum.parts[key] / sum.total * 100;
  const shown = m => PARTS.filter(([key]) => key !== 'extra' || m.experts);

  function drawStack(m, c) {
    // One bar per layer: solid is read for this token, pale is stored but skipped. Full width is the fullest layer at the slider's end.
    const at = m.contexts[c], most = Math.max(...Object.values(m.contexts.at(-1).bars).flat());
    $('stack').replaceChildren(...[...m.layers].map(kind => {
      const [stored, read] = at.bars[kind], wide = Math.max(stored, read);
      const row = el('i', kind === 'L' ? 'linear' : kind === 'W' ? 'window' : '');
      row.style.setProperty('--v', wide / most);
      row.style.setProperty('--r', wide ? read / wide : 0);
      return row;
    }));
    const n = kind => [...m.layers].filter(k => k === kind).length;
    const scale = 'One bar per layer. Full width is 128,000 tokens of this model, so widths don’t compare between models. ';
    $('notes-text').textContent = m.how ? `Stores ${gb(at.stored)} and reads ${gb(at.gb)} for this token. Solid is read, pale is skipped.${at.gb > at.stored ? ' It reads more than it stores because several layers read the same notes.' : ''} ${scale}${m.how}`
      : `${gb(at.gb)} for this token. A full layer keeps ${Math.round(at.bars.F[0] / data.contexts[c]).toLocaleString('en')} bytes for each token of conversation. ${scale}` +
        (n('W') ? `${n('F')} layers read everything and ${n('W')} stop at ${m.window.toLocaleString('en')} tokens.` : `All ${n('F')} layers read everything.`);
  }

  function drawGrid(m, u, users) {
    const grid = $('grid');
    if (!m.experts) {
      grid.className = 'solid';
      grid.replaceChildren(el('span', '', 'All of them'));
      $('weights-text').textContent = `${gb(m.weights_gb)} at ${m.bits} bits per weight, all of it, ${users > 1 ? `read once per step for ${people(users)}` : 'for one person'}.`;
      return;
    }
    const [count, used] = m.experts, lit = Math.round(m.users[u].share * count);
    const always = m.always_gb, every = m.weights_gb - always, read = always + m.users[u].share * every;
    grid.className = 'split';
    // The solid strip is what every token reads. Its height is its share of all the weights.
    const strip = el('div', 'always'), squares = el('div', 'experts');
    strip.style.setProperty('--v', always / m.weights_gb);
    squares.style.setProperty('--cols', count > 256 ? 32 : 16);
    // Light the squares in a shuffled order that never changes, so more people only ever add squares.
    const order = Array.from({length: count}, (_, i) => i);
    for (let i = count - 1, seed = 7; i > 0; i--) {
      seed = seed * 16807 % 2147483647;
      const j = seed % (i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
    const on = new Set(order.slice(0, lit));
    squares.replaceChildren(...Array.from({length: count}, (_, i) => el('i', on.has(i) ? 'on' : '')));
    grid.replaceChildren(strip, squares);
    $('weights-text').textContent = `One square per expert in a layer. Your token uses ${used} of ${count}. ` +
      (users > 1 ? `${people(users)} together use about ${lit}. ` : '') +
      `The strip on top is the ${gb(always)} every token uses. Together about ${gb(read)} per step, at ${m.bits} bits per expert weight.` +
      (m.aside_gb ? ` Another ${gb(m.aside_gb)} is a lookup table, kept off the chip and not counted.` : '');
  }

  function drawSplit(m, now, users) {
    $('total').textContent = `${num(now.total)} J per token`;
    // Without readings, only the unexplained part is in doubt, so the range moves that and not the notes.
    const moves = m.read.length ? now.total : now.total - now.parts.cache, stays = now.total - moves;
    $('range').textContent = `${num(moves * m.band[0] + stays)} to ${num(moves * m.band[1] + stays)} J ` + (!m.read.length
      ? `covers the gaps we have seen in other expert models. The real figure could be well above or below our total. We have no readings of this model, small groups or long conversations.`
      : `is how closely we fit GPU readings of short conversations. Long ones are less certain.${users < 8 ? ' So are small groups: our readings start at 8 requests at once.' : ''}`);
    $('split').replaceChildren(...shown(m).map(([key, cls]) => {
      const bar = el('i', cls);
      bar.style.flexGrow = grow(now, key);
      return bar;
    }));
    $('parts').replaceChildren(...shown(m).map(([key, cls, name, note]) => {
      const row = el('li'), words = el('div');
      const why = key !== 'extra' ? note : m.own ? 'Set from GPU readings of this model' : 'Our average for expert models, not a reading of this one';
      words.append(el('b', '', pct(now.parts[key] / now.total)), ` ${name}`, el('span', 'sub', `${num(now.parts[key])} J. ${why}`));
      row.append(el('i', cls), words);
      return row;
    }));
  }

  function columns(id, m, steps, at, sizes, label, whole) {
    const box = $(id).querySelector('[data-chart]');
    const most = Math.max(...sizes.map(s => s.total));
    const list = el('ol', 'columns');
    steps.forEach((step, i) => {
      const item = el('li', i === at ? 'now' : ''), bar = el('div');
      bar.style.setProperty('--v', whole ? 1 : sizes[i].total / most);
      for (const [key, cls] of shown(m).toReversed()) {
        const part = el('i', cls);
        part.style.flexGrow = grow(sizes[i], key);
        bar.append(part);
      }
      const spoken = shown(m).map(([key, , name]) => `${name} ${pct(sizes[i].parts[key] / sizes[i].total)}`).join(', ');
      item.append(el('b', '', num(sizes[i].total)), bar, el('span', '', label(step)), el('span', 'sr', spoken));
      if (i === at) item.setAttribute('aria-current', 'true');
      list.append(item);
    });
    box.replaceChildren(list);
    // On a narrow screen, keep the chosen column in view.
    const now = list.children[at];
    box.scrollLeft = now.offsetLeft + now.offsetWidth - box.clientWidth;
    $(id).querySelector('[data-keys]').replaceChildren(...shown(m).map(([, cls, name]) => {
      const key = el('span');
      key.append(el('i', cls), name);
      return key;
    }));
  }

  function drawPrompt(m, c, now, tokens) {
    $('by-prompt').hidden = !m.contexts[c].prompt;
    $('no-prompt').hidden = !$('by-prompt').hidden;
    $('no-prompt').textContent = `We can’t draw this for ${m.name} yet. It picks which notes to compare with, so a long prompt should grow more slowly than our formula says.`;
    if (!m.contexts[c].prompt) return;
    const at = m.contexts[c], write = now.total * data.answer;
    const rows = [
      ['Read it all from scratch', [['maths', at.prompt[0]], ['cache', at.prompt[1]]]],
      ['Read it with 90% saved', [['maths', at.cached[0]], ['cache', at.cached[1] + at.cached[2]]]],
      [`Write ${data.answer} tokens`, [['use', write]]],
    ].map(([name, parts]) => ({name, parts, sum: parts.reduce((a, [, v]) => a + v, 0)}));
    const most = Math.max(...rows.map(r => r.sum));
    $('prompt-title').textContent = `${m.name} and a prompt of ${tokens.toLocaleString('en')} tokens`;
    $('prompt-text').textContent = 'Watt-hours for the whole job, at the chip. It follows the sliders at the top.';
    $('prompt-rows').replaceChildren(...rows.map(r => {
      const row = el('li', 'job'), bar = el('div', 'bar');
      for (const [cls, v] of r.parts) {
        const part = el('i', cls);
        part.style.setProperty('--v', v / most);
        bar.append(part);
      }
      bar.append(el('span', '', `${num(r.sum / 3600)} Wh`));
      row.append(el('b', '', r.name), bar);
      return row;
    }));
  }

  function drawReadings(m) {
    $('by-reading').hidden = !m.read.length;
    $('no-reading').hidden = !!m.read.length;
    $('no-reading').textContent = `We have no H100 readings of ${m.name} that we can use, so its unexplained part is our average for expert models. Treat it as the roughest drawing here.`;
    if (!m.read.length) return;
    const most = Math.max(...m.read.flatMap(r => [r.j, r.ours]));
    const lengths = m.read.map(r => Math.round(r.context / 100) * 100), low = Math.min(...lengths), high = Math.max(...lengths);
    $('reading-text').textContent = `${m.name}, joules per token on H100s, at about ${low === high ? low.toLocaleString('en') : `${low.toLocaleString('en')} to ${high.toLocaleString('en')}`} tokens. Requests at once along the bottom, then the number of chips. ${m.read.length} of the ${m.runs} runs we have with 8 to 256 requests at once.`;
    const list = el('ol', 'columns pairs');
    for (const r of m.read) {
      const item = el('li'), bars = el('div');
      for (const [cls, v, name] of [['use', r.j, 'Reading'], ['ours', r.ours, 'Our estimate']]) {
        const side = el('span'), bar = el('i', cls);
        bar.style.setProperty('--v', v / most);
        side.append(el('b', '', num(v)), el('span', 'sr', name), bar);
        bars.append(side);
      }
      const foot = el('span', '', r.users);
      foot.append(el('small', '', r.chips > 1 ? `${r.chips} chips` : '1 chip'));
      item.append(bars, foot);
      list.append(item);
    }
    $('reading-chart').replaceChildren(list);
  }

  function draw() {
    const m = data.models[$('model').value], c = +$('context').value, u = +$('users').value;
    const tokens = data.contexts[c], users = data.users[u], now = energy(m, c, u);
    const length = `${tokens.toLocaleString('en')} tokens`;
    $('context-out').textContent = length;
    $('users-out').textContent = users;
    $('context').setAttribute('aria-valuetext', length);
    $('users').setAttribute('aria-valuetext', people(users));
    $('anatomy-title').textContent = `${m.name}, one new token`;
    $('design').textContent = m.note;
    drawStack(m, c);
    drawGrid(m, u, users);
    drawSplit(m, now, users);
    const biggest = shown(m).filter(([key]) => key !== 'extra').reduce((a, b) => now.parts[b[0]] > now.parts[a[0]] ? b : a)[0];
    $('reading').textContent = (m.experts ? 'Of the parts we can explain, ' : 'Here ') + {
      weights: users > 1 ? 'reading weights costs the most. More people sharing would shrink that part.' : 'reading weights costs the most, because one person pays for all of it.',
      maths: 'maths and the rest costs the most. The conversation is short and the weights are well shared.',
      cache: 'reading notes costs the most. A shorter conversation would shrink that part. More people sharing would not.',
    }[biggest];
    columns('by-context', m, data.contexts, c, data.contexts.map((_, i) => energy(m, i, u)), t => `${t / 1000}k`, false);
    const [first, last] = [0, data.contexts.length - 1].map(i => energy(m, i, u).total);
    $('by-context-text').textContent = `${m.name}, ${users > 1 ? `with ${people(users)} sharing` : 'with one person using it'}. Tokens in the conversation along the bottom, doubling each time. ${
      last < first * 1.2 ? 'It hardly changes here, because reading notes is a small part of the total.' : 'The steps get longer, so the last bars grow the most.'}`;
    columns('by-users', m, data.users, u, data.users.map((_, i) => energy(m, c, i)), String, true);
    $('by-users-text').textContent = `${m.name} at ${length}. Each column is 100%. Joules per token are on top, people sharing along the bottom.`;
    const notes = (m.contexts[c].stored + m.summary_gb) * users, chips = Math.ceil((m.weights_gb + notes) / data.memory);
    $('memory').textContent = `Everyone’s notes ${m.summary_gb ? 'and summaries ' : ''}have to fit in memory too. For ${people(users)} at ${length} that is ${gb(notes)}, on top of ${gb(m.weights_gb)} of weights: at least ${chips} H100 chip${chips > 1 ? 's' : ''}. We don’t add a separate cost for spreading the work over more chips.`;
    drawPrompt(m, c, now, tokens);
    drawReadings(m);
  }

  $('model').value = data.start.model;
  $('context').value = data.contexts.indexOf(data.start.context);
  $('users').value = data.users.indexOf(data.start.users);
  $('dials').addEventListener('input', draw);
  $('dials').addEventListener('submit', event => event.preventDefault());
  draw();
  for (const id of ['dials', 'anatomy', 'by-context', 'by-users']) $(id).hidden = false;
})();
