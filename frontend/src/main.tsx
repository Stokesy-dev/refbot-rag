import { StrictMode, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  PanelLeft,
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
} from './rulings';
import { Answer, Card, Home } from './Question';

const navigation = [
  { name: 'Home', icon: House },
  { name: 'All questions', icon: BookOpen },
  { name: 'Recent', icon: History },
  { name: 'Saved', icon: Star },
];
const same = (a: Ruling, b: Ruling) =>
  a.mode === b.mode && a.question === b.question;
function App() {
  const [page, setPage] = useState('Home');
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState<Ruling>();
  const [pending, setPending] = useState('');
  const [draft, setDraft] = useState('');
  const [recent, setRecent] = useState<Ruling[]>([]);
  const [saved, setSaved] = useState<Ruling[]>([]);
  const request = useRef<AbortController | null>(null);
  const [dark, setDark] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const close = () => document.body.classList.remove('open');
  function back() {
    request.current?.abort();
    setPending('');
    setAnswer(undefined);
    close();
    window.scrollTo(0, 0);
  }
  function go(next: string, text = '') {
    back();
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
  async function submit(text: string) {
    back();
    setDraft(text);
    setPending(text);
    const controller = new AbortController();
    request.current = controller;
    const result = await ask(text, controller.signal);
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
  const isSaved = !!answer && saved.includes(answer);
  const toggleMenu = () =>
    document.body.classList.toggle(
      matchMedia('(max-width:980px)').matches ? 'open' : 'collapsed',
    );
  return (
    <>
      <button id="shade" aria-label="Close navigation" onClick={close} />
      <aside>
        <button className="brand" onClick={() => go('Home')}>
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
      <div className="shell">
        <header>
          <button aria-label="Toggle navigation" onClick={toggleMenu}>
            <PanelLeft />
          </button>
          <button className="mobile" onClick={() => go('Home')}>
            REFBOT
          </button>
          <span className="crumb">{active}</span>
          <div className="badge" style={{ marginLeft: 'auto' }}>
            2024/25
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
              <p role="status">Checking the 2024/25 rulebook…</p>
              <button className="soft" onClick={back}>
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
                    ? prev.filter((x) => x !== answer)
                    : [answer, ...prev.filter((x) => !same(x, answer))],
                )
              }
              back={back}
              browse={() => browse()}
              retry={() => submit(answer.question)}
            />
          ) : page === 'Home' ? (
            <Home initial={draft} browse={browse} open={show} submit={submit} />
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
                    <Card key={r.mode + r.question} r={r} open={show} />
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
    </>
  );
}
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
