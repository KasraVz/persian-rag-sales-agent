// Chat client. Renders the answer AND its trace — the trace is not a debug
// affordance here, it is the product: every answer says which layer produced it
// and what it stood on.
const chat = document.getElementById('chat');
const input = document.getElementById('q');

const ROUTE_HINT = {
  'db': 'قیمت‌ها از ردیف دیتابیس خوانده شدند، تولید نشدند',
  'db-empty': 'کوئری صفر ردیف برگرداند — موجودی ساختگی تولید نشد',
  'kb': 'پاسخ از سند، همراه با منبع',
  'recommend': 'رتبه‌بندی از موتور امتیازدهی، نه از مدل زبانی',
  'ask': 'معیاری در جمله نبود — پرسیدن، به‌جای حدس زدن',
  'out-of-scope': 'دروازه‌ی حوزه جلوی پاسخ‌دادن را گرفت',
  'refuse': 'زیر آستانه‌ی شباهت — اعتراف به ندانستن',
};

function add(cls, txt) {
  const el = document.createElement('div');
  el.className = cls;
  el.textContent = txt;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

function addTrace(j) {
  const el = document.createElement('div');
  el.className = 'trace';
  const bits = [`مسیر: ${j.route_label || j.route}`];
  if (j.top_score !== null && j.top_score !== undefined) bits.push(`شباهت ${j.top_score}`);
  if (j.retriever) bits.push(`بازیاب ${j.retriever}`);
  if (j.phrased_by) bits.push(`بیان ${j.phrased_by}`);
  if (j.latency_ms !== null && j.latency_ms !== undefined) bits.push(`${j.latency_ms}ms`);
  const hint = ROUTE_HINT[j.route] ? `\n${ROUTE_HINT[j.route]}` : '';
  el.textContent = bits.join(' · ') + `\nتکیه بر: ${j.grounding}` + hint;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
}

function ask(el) {
  input.value = el.textContent.trim();
  send(new Event('chip'));
}

async function send(e) {
  if (e && e.preventDefault) e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  input.value = '';
  add('msg me', q);
  const pending = add('typing', '…');

  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ q }),
    });
    const j = await r.json();
    pending.remove();
    add('msg ai', j.text);
    addTrace(j);
  } catch (err) {
    pending.remove();
    add('msg ai', 'ارتباط با سرور برقرار نشد.');
  }
}

// ── scripted demo ───────────────────────────────────────────────────────────
// Plays the routing table in order, ending on the two out-of-scope refusals.
// Exists so anyone — including someone who has never seen the repo — can record
// the demo, or land on ?demo=1 and watch it without typing a word. The refusals
// come last on purpose: they are the differentiator.
const SCRIPT = [
  'سانسوریا موجود دارید؟',
  'هر چند وقت باید آب بدهم؟',
  'کدام گیاه برای گربه سمی است؟',
  'اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟',
  'مونسترا موجود دارید؟',
  'قیمت دلار فردا چقدر می‌شود؟',
  'پایتخت فرانسه کجاست؟',
];

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let playing = false;

async function playDemo(pause = 1500, steps = SCRIPT.length) {
  if (playing) return;
  playing = true;
  const button = document.getElementById('play');
  if (button) { button.disabled = true; button.textContent = 'در حال اجرا…'; }
  chat.replaceChildren();
  for (const q of SCRIPT.slice(0, steps)) {
    input.value = q;
    await send(new Event('demo'));
    await sleep(pause);
  }
  if (button) { button.disabled = false; button.textContent = '▶ اجرای دموی کامل'; }
  playing = false;
}

document.getElementById('askform').addEventListener('submit', send);
document.querySelectorAll('.chip').forEach((c) => c.addEventListener('click', () => ask(c)));
document.getElementById('play')?.addEventListener('click', () => playDemo());

// ?demo=1 autoplays. ?demo=fast&steps=N renders exactly the first N exchanges
// and stops — that is how scripts/make_gif.py captures each frame as a real
// page render rather than a mock-up.
const params = new URLSearchParams(location.search);
const mode = params.get('demo');
const steps = parseInt(params.get('steps') || '', 10);
if (mode) {
  playDemo(mode === 'fast' ? 120 : 1500, Number.isNaN(steps) ? SCRIPT.length : steps)
    .then(() => { document.body.dataset.demoDone = '1'; });
}
