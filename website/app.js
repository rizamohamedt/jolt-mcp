// Keep every command readable and the video playable without JavaScript.
for (const pre of document.querySelectorAll('pre')) {
  const box = document.createElement('div');
  box.className = 'codebox';
  pre.before(box);
  box.append(pre);
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = 'copy';
  button.setAttribute('aria-live', 'polite');
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent.trimEnd());
      button.textContent = 'copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(pre);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'selected';
    }
    setTimeout(() => { button.textContent = 'copy'; }, 1600);
  });
  box.append(button);
}

const filter = document.querySelector('.filter');
if (filter) {
  const input = filter.querySelector('input');
  const status = filter.querySelector('[role="status"]');
  const rows = [...document.querySelectorAll('.tool')];
  function update() {
    const term = input.value.toLowerCase().trim().replaceAll(' ', '_');
    let count = 0;
    for (const row of rows) {
      const words = row.textContent.toLowerCase().replaceAll(' ', '_');
      row.hidden = !words.includes(term);
      if (!row.hidden) count++;
    }
    status.textContent = count ? count + ' / ' + rows.length : 'no matches';
  }
  function reveal() {
    const row = document.getElementById(location.hash.slice(1));
    if (!row?.matches('.tool')) return;
    input.value = '';
    update();
    row.open = true;
    row.scrollIntoView({block: 'start'});
  }
  filter.hidden = false;
  input.addEventListener('input', update);
  window.addEventListener('hashchange', reveal);
  update();
  reveal();
}

const editor = document.querySelector('.editor');
if (editor) {
  const choices = [...document.querySelectorAll('.options button')];
  const commands = [...document.querySelectorAll('.command')];
  function activate(index) {
    commands.forEach((panel, i) => { panel.hidden = i !== index; });
    choices.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
  }
  choices.forEach((button, i) => button.addEventListener('click', () => activate(i)));
  activate(0);

  const video = document.querySelector('video');
  const dialog = document.querySelector('dialog');
  const seek = document.querySelector('.seek');
  const play = document.querySelector('.play');
  const time = editor.querySelector('time');
  const pad = n => String(n).padStart(2, '0');
  const show = frame => {
    seek.value = Math.min(frame, 149);
    time.textContent = '00:' + pad(Math.floor(frame / 30)) + ':' + pad(frame % 30);
    seek.setAttribute('aria-valuetext', (frame / 30).toFixed(2) + ' seconds');
    editor.style.setProperty('--position', (frame / 150 * 100) + '%');
  };
  function jump(frame) {
    if (dialog.open || !video.paused) video.currentTime = frame / 30;
    show(frame);
  }
  let animation;
  function tick() {
    show(video.ended ? 0 : Math.round(video.currentTime * 30));
    if (!video.paused) animation = requestAnimationFrame(tick);
  }
  function toggle() {
    play.setAttribute('aria-label', video.paused ? 'play timeline audio' : 'pause timeline audio');
    play.querySelector('path').setAttribute('d', video.paused ? 'M6 4 20 12 6 20Z' : 'M5 4h5v16H5ZM14 4h5v16h-5Z');
    cancelAnimationFrame(animation);
    tick();
  }
  show(45);
  video.addEventListener('play', toggle);
  video.addEventListener('pause', toggle);
  video.addEventListener('ended', () => show(0));
  video.addEventListener('seeked', () => {
    if (dialog.open || !video.paused) show(Math.round(video.currentTime * 30));
  });
  play.addEventListener('click', () => {
    if (!video.paused) return video.pause();
    video.currentTime = Number(seek.value) / 30;
    video.play().catch(() => document.querySelector('#watch').click());
  });
  seek.addEventListener('input', () => jump(Number(seek.value)));
  document.querySelector('#prev').addEventListener('click', () => {
    const f = Number(seek.value);
    jump(f > 114 ? 114 : f > 45 ? 45 : 0);
  });
  document.querySelector('#next').addEventListener('click', () => {
    const f = Number(seek.value);
    jump(f < 45 ? 45 : f < 114 ? 114 : 0);
  });
  document.querySelector('#watch').addEventListener('click', event => {
    event.preventDefault();
    dialog.showModal();
    jump(0);
    video.play().catch(() => video.focus());
  });
  dialog.addEventListener('close', () => video.pause());
}

const comparison = document.querySelector('.compare');
if (comparison) {
  const gain = document.getElementById('gain');
  const radius = document.getElementById('radius');
  const group = document.getElementById('stratum');
  const fit = document.getElementById('fit');
  const rows = [...comparison.querySelectorAll('[data-counts]')];
  // Preserve shared settings when switching datasets. Clip groups belong to one dataset.
  const datasets = comparison.querySelectorAll('.datasets a');
  const params = new URLSearchParams(location.search);
  for (const filter of [gain, radius]) {
    const value = params.get(filter.id);
    if ([...filter.options].some(option => option.value === value)) filter.value = value;
  }
  const paired = document.getElementById('paired');
  const opponent = document.getElementById('opponent');
  const review = document.querySelector('[data-review]');
  const scores = review && JSON.parse(review.dataset.review);
  function updateReview() {
    const values = scores[gain.value][group.value][radius.value];
    review.querySelectorAll('tbody tr').forEach((row, i) => {
      row.querySelectorAll('td').forEach((cell, j) => {
        cell.textContent = values[i][j];
      });
    });
    review.querySelector('caption').textContent =
      [gain, group, radius].map(field => field.selectedOptions[0].text).join(' · ');
  }
  const reference = comparison.querySelector('.reference');
  const clips = new Map(rows.map(row => [row, JSON.parse(row.dataset.clips)]));
  function condition(data) {
    const variant = gain.value === 'quiet' ? 'transfer_quiet' : 'transfer';
    return fit?.value === 'transfer' && data[variant] ? variant : gain.value;
  }
  function pairedResult() {
    const series = row => {
      const data = clips.get(row);
      return data[condition(data)][group.value][radius.value];
    };
    const ours = series(reference);
    const theirs = series(rows[opponent.value]);
    const record = [0, 0, 0];
    let diff = 0;
    for (let i = 0; i < ours.length; i++) {
      const delta = Number(ours[i]) - Number(theirs[i]);
      record[1 - Math.sign(delta)]++;
      diff += delta;
    }
    const points = 100 * diff / (3 * ours.length);
    paired.querySelector('#margin').textContent =
      (points > 0 ? '+' : '') + points.toFixed(1) + ' percentage points';
    paired.querySelectorAll('i').forEach((part, i) => {
      part.style.flexGrow = record[i];
    });
    paired.querySelector('#record').textContent =
      'more hits on ' + record[0] + ' clips · tied on ' + record[1] + ' · fewer on ' + record[2];
    paired.hidden = false;
  }
  const inspector = document.querySelector('#inspect');
  const example = document.querySelector('#example');
  const samples = inspector && JSON.parse(inspector.dataset.examples);
  function showExample(event) {
    if (!inspector) return;
    if (!event || event.target === group) {
      example.replaceChildren();
      samples.forEach((clip, index) => {
        if (group.value && clip.group !== group.value) return;
        const offset = Math.floor(clip.start / 60) + ':' + String(clip.start % 60).padStart(2, '0');
        example.add(new Option(clip.source + ' · ' + offset, index));
      });
    }
    const clip = samples[example.value];
    inspector.querySelector('#lecture').href = clip.page;
    const panel = inspector.querySelector('.tracks');
    panel.replaceChildren();
    const tolerance = Number(radius.value);
    function track(name, values, kind) {
      const line = document.createElement('div');
      const axis = document.createElement('div');
      const title = document.createElement('strong');
      const text = document.createElement('span');
      axis.className = 'axis ' + kind;
      axis.setAttribute('aria-hidden', 'true');
      const times = [...values].sort((a, b) => a - b);
      let target = 0, hits = 0;
      for (const t of times) {
        const mark = document.createElement('i');
        mark.style.left = t / 360 + '%';
        if (kind === 'truth') {
          mark.style.width = tolerance / 180 + '%';
        } else if (kind === 'pick') {
          while (target < clip.truth.length && clip.truth[target] < t - tolerance) target++;
          if (target < clip.truth.length && Math.abs(clip.truth[target] - t) <= tolerance) {
            mark.className = 'hit';
            target++;
            hits++;
          }
        }
        axis.append(mark);
      }
      title.textContent = name + (kind === 'pick' ? ' · ' + hits + '/3' : '');
      text.textContent = times.map(t => (t / 1000).toFixed(3)).join('   ') || 'no picks';
      line.append(title, text, axis);
      panel.append(line);
    }
    track(clip.heard ? 'captions' : 'marked starts', clip.truth, 'truth');
    if (clip.heard) track('audible starts', clip.heard, 'heard');
    track('jolt speech', clip[gain.value][rows.indexOf(reference)], 'pick');
    track(opponent.selectedOptions[0].text, clip[gain.value][opponent.value], 'pick');
    inspector.hidden = false;
  }

  function updateChart(event) {
    showExample(event);
    if (event?.target === example) return;
    pairedResult();
    if (event?.target === opponent) return;
    if (review && event?.target !== fit) updateReview();
    const query = new URLSearchParams();
    if (gain.value !== 'original') query.set('gain', gain.value);
    if (radius.value !== '500') query.set('radius', radius.value);
    for (const link of datasets) link.search = query.toString();
    const variant = gain.value === 'quiet' ? 'transfer_quiet' : 'transfer';
    for (const row of rows) {
      const counts = JSON.parse(row.dataset.counts);
      // A training-set change only updates the fitted baselines in the live region.
      if (event?.target === fit && !counts[variant]) continue;
      const key = condition(counts);
      const [hits, labels] = counts[key][group.value][radius.value];
      const recall = (100 * hits / labels).toFixed(1) + '%';
      const meter = row.querySelector('meter');
      const training = counts[variant] ? ', trained on ' + fit.selectedOptions[0].text : '';
      meter.value = hits / labels;
      meter.setAttribute('aria-valuetext', recall + ', ' + hits + ' of ' + labels + training);
      row.children[2].textContent = hits + ' / ' + labels;
      row.querySelector('b').textContent = recall;
    }
  }
  comparison.addEventListener('change', updateChart);
  updateChart();
}
