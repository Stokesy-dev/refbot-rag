import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  PanelLeft,
  Trophy,
  Columns2,
  Moon,
  Sun,
  Search,
  House,
  BookOpen,
  History,
  Star,
} from 'lucide-react';
import './style.css';
import {
  ask,
  examples,
  matches,
  topicFor,
  topics,
  type Ruling,
  type AnswerStage,
  type Edition,
} from './rulings';
import { Answer, Card, Home } from './Question';

import { Practice } from './Practice';
import { Compare } from './Compare';
const navigation = [
  { name: 'Home', icon: House },
  { name: 'All questions', icon: BookOpen },
  { name: 'Compare editions', icon: Columns2 },
  { name: 'Referee practice', icon: Trophy },
  { name: 'Recent', icon: History },
  { name: 'Saved', icon: Star },
];
const identity = (r: Ruling) =>
  JSON.stringify([
    r.mode,
    r.edition ?? 'IFAB 2024/25',
    r.history ?? [],
    r.question,
  ]);
const rulingEdition = (r: Ruling): Edition =>
  r.edition === 'IFAB 2025/26' ? '2025/26' : '2024/25';
const same = (a: Ruling, b: Ruling) => identity(a) === identity(b);
function App() {
  const [page, setPage] = useState('Home');
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState<Ruling>();
  const [trail, setTrail] = useState<Ruling[]>([]);
  const [edition, setEdition] = useState<Edition>('2024/25');
  const [pendingEdition, setPendingEdition] = useState<Edition>('2024/25');
  const [pending, setPending] = useState('');
  const [stage, setStage] = useState<AnswerStage>('retrieving');
  const [draft, setDraft] = useState('');
  const [recent, setRecent] = useState<Ruling[]>([]);
  const [saved, setSaved] = useState<Ruling[]>([]);
  const request = useRef<AbortController | null>(null);
  const [dark, setDark] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const [mobile, setMobile] = useState(
    () => matchMedia('(max-width:980px)').matches,
  );
  const [drawer, setDrawer] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const toggle = useRef<HTMLButtonElement>(null);
  const brand = useRef<HTMLButtonElement>(null);
  const close = () => setDrawer(false);
  useEffect(() => {
    const media = matchMedia('(max-width:980px)');
    const resize = () => {
      setMobile(media.matches);
      close();
    };
    media.addEventListener('change', resize);
    return () => media.removeEventListener('change', resize);
  }, []);
  useEffect(() => {
    if (drawer) brand.current?.focus();
    else if (document.activeElement?.closest('aside') && mobile)
      toggle.current?.focus();
  }, [drawer, mobile]);

  function back() {
    request.current?.abort();
    setPending('');
    setAnswer(undefined);
    close();
    window.scrollTo(0, 0);
  }
  function previous() {
    back();
    setAnswer(trail.at(-1));
    setTrail(trail.slice(0, -1));
  }
  function go(next: string, text = '') {
    back();
    setTrail([]);
    setPage(next);
    setQuery(text);
    setDraft('');
  }
  function browse(text = '') {
    go('All questions', text);
    requestAnimationFrame(() => input.current?.focus());
  }
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        browse();
      }
      if (e.key === 'Escape') close();
    }
    window.addEventListener('keydown', key);
    return () => {
      window.removeEventListener('keydown', key);
      request.current?.abort();
    };
  }, []);
  function show(r: Ruling) {
    setAnswer(r);
    setPending('');
    window.scrollTo(0, 0);
    if (r.status === 'answered')
      setRecent((list) => [r, ...list.filter((x) => !same(x, r))].slice(0, 30));
  }
  async function submit(
    text: string,
    history: string[] = [],
    selected = edition,
  ) {
    back();
    if (!history.length) setDraft(text);
    setStage('retrieving');
    setPendingEdition(selected);
    setPending(text);
    const controller = new AbortController();
    request.current = controller;
    const result = await ask(
      text,
      controller.signal,
      history,
      (nextStage) => {
        if (!controller.signal.aborted) setStage(nextStage);
      },
      selected,
    );
    if (!controller.signal.aborted) show(result);
  }
  const list =
    page === 'Saved'
      ? saved
      : page === 'Recent'
        ? recent
        : page === 'All questions'
          ? examples
          : examples.filter((r) => topicFor(r)?.name === page);
  const filtered = matches(list, query);
  const active = answer ? 'Ruling' : pending ? 'Checking rulebook' : page;
  const isSaved = !!answer && saved.some((x) => same(x, answer));
  const toggleMenu = () =>
    mobile ? setDrawer(!drawer) : setCollapsed(!collapsed);
  return (
    <div
      className={mobile ? (drawer ? 'open' : '') : collapsed ? 'collapsed' : ''}
    >
      <button id="shade" aria-label="Close navigation" onClick={close} />
      <aside id="navigation">
        <button ref={brand} className="brand" onClick={() => go('Home')}>
          <svg
            width="29"
            height="29"
            viewBox="0 0 30 30"
            fill="none"
            stroke="#28251f"
            strokeWidth="2"
          >
            <rect x="2" y="2" width="26" height="26" rx="6" fill="#ffdc68" />
            <path d="M2 15h26M10 2v5h10V2M10 28v-5h10v5" />
            <circle cx="15" cy="15" r="4" fill="#fffefa" />
          </svg>
          REFBOT
        </button>
        <nav>
          <button className="quick" onClick={() => browse()}>
            <Search />
            Search rules<kbd>⌘ K</kbd>
          </button>
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={active === name ? 'active' : ''}
              onClick={() => go(name)}
            >
              <Icon />
              {name}
              {name === 'Saved' && <span className="end">{saved.length}</span>}
            </button>
          ))}
          <small>Browse by topic</small>
          {topics.map(({ name, icon: Icon, color }) => (
            <button
              key={name}
              className={active === name ? 'active' : ''}
              onClick={() => go(name)}
            >
              <span className="tile" style={{ background: color }}>
                <Icon />
              </span>
              {name}
              <span className="end">
                {examples.filter((r) => topicFor(r)?.name === name).length}
              </span>
            </button>
          ))}
        </nav>
        <div className="sidefoot">
          <a href="/api/rulebook.pdf" target="_blank" rel="noreferrer">
            <b>IFAB Laws of the Game ↗</b>2024/25 edition
          </a>
        </div>
      </aside>
      <div className="shell" inert={drawer}>
        <header>
          <button
            ref={toggle}
            aria-controls="navigation"
            aria-expanded={mobile ? drawer : !collapsed}
            aria-label="Toggle navigation"
            onClick={toggleMenu}
          >
            <PanelLeft />
          </button>
          <button className="mobile" onClick={() => go('Home')}>
            REFBOT
          </button>
          <span className="crumb">{active}</span>
          <div className="badge" style={{ marginLeft: 'auto' }}>
            {answer
              ? rulingEdition(answer)
              : pending
                ? pendingEdition
                : page === 'Compare editions' ||
                    page === 'Saved' ||
                    page === 'Recent'
                  ? '2024/25 · 2025/26'
                  : page === 'Home'
                    ? edition
                    : '2024/25'}
          </div>
          <button
            aria-label="Toggle theme"
            className="icon"
            onClick={() => {
              document.body.classList.toggle('dark');
              setDark(!dark);
            }}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
        </header>
        <main>
          {pending ? (
            <div className="page">
              <h1>{pending}</h1>
              <p role="status">
                {stage === 'retrieving'
                  ? `Searching the ${pendingEdition} rulebook…`
                  : 'Preparing the answer and checking its citations…'}
              </p>
              <button className="soft" onClick={previous}>
                Cancel
              </button>
            </div>
          ) : answer ? (
            <Answer
              r={answer}
              saved={isSaved}
              save={() =>
                setSaved((prev) =>
                  isSaved
                    ? prev.filter((x) => !same(x, answer))
                    : [answer, ...prev.filter((x) => !same(x, answer))],
                )
              }
              key={identity(answer)}
              back={previous}
              browse={() => browse()}
              retry={() =>
                submit(answer.question, answer.history, rulingEdition(answer))
              }
              follow={(text) => {
                setTrail([...trail.slice(-9), answer]);
                const history = answer.history ?? [];
                submit(
                  text,
                  history.length
                    ? [history[0], answer.question]
                    : [answer.question],
                  rulingEdition(answer),
                );
              }}
            />
          ) : page === 'Compare editions' ? (
            <Compare />
          ) : page === 'Referee practice' ? (
            <Practice />
          ) : page === 'Home' ? (
            <Home
              edition={edition}
              setEdition={setEdition}
              initial={draft}
              browse={browse}
              open={show}
              submit={submit}
            />
          ) : (
            <div className="page">
              <h1>{page}</h1>
              <div className="search">
                <Search />
                <input
                  ref={input}
                  aria-label="Search questions"
                  type="search"
                  placeholder="Try offside or handball"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </div>
              <div className="panel">
                {filtered.length ? (
                  filtered.map((r) => (
                    <Card key={identity(r)} r={r} open={show} />
                  ))
                ) : (
                  <div className="empty">
                    {list.length
                      ? 'No matching examples. Try fewer words.'
                      : page === 'Saved'
                        ? 'Use the star on a ruling to save it here.'
                        : 'Open a question to start your history.'}
                  </div>
                )}
              </div>
              <p className="fine">
                Saved rulings and recent questions clear when you reload.
              </p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
