import { useState } from 'react';
import {
  Search,
  Shuffle,
  Star,
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  ArrowRight,
  Scale,
} from 'lucide-react';
import {
  editions,
  examples,
  featured,
  matches,
  topicFor,
  type Edition,
  type Ruling,
} from './rulings';

type Open = (r: Ruling) => void;
export function Card({
  r,
  open,
  title,
}: {
  r: Ruling;
  open: Open;
  title?: string;
}) {
  const topic = r.mode === 'sample' ? topicFor(r) : undefined;
  const Icon = topic?.icon ?? Scale;
  return (
    <button className="item" onClick={() => open(r)}>
      <span className="tile" style={{ background: topic?.color ?? '#f9df87' }}>
        <Icon />
      </span>
      <span>
        <small>
          {topic?.name ?? 'Live answer'} · {r.edition ?? 'IFAB 2024/25'}
          {r.sources[0]?.law ? ' · ' + r.sources[0].law : ''}
        </small>
        {title ?? r.question}
        {r.history?.length ? (
          <small>Following {r.history.join(' → ')}</small>
        ) : null}
      </span>
      <ArrowUpRight />
    </button>
  );
}
export function Home({
  browse,
  open,
  submit,
  initial,
  edition,
  setEdition,
}: {
  browse: (term: string) => void;
  open: Open;
  submit: (q: string) => void;
  initial: string;
  edition: Edition;
  setEdition: (edition: Edition) => void;
}) {
  const [text, setText] = useState(initial);
  const filtered = matches(examples, text);
  function search() {
    if (filtered.length === 1) open(filtered[0]);
    else browse(filtered.length ? text : '');
  }
  return (
    <div className="home">
      <div>
        <div className="bar">
          Football rules · {examples.length} example rulings
        </div>
        <h1>
          What’s the
          <br />
          <mark>right call?</mark>
        </h1>
        <p className="intro">
          Find a match situation, check the ruling and see the exact wording in
          the Laws of the Game.
        </p>
        <form
          className="ask panel"
          onSubmit={(e) => {
            e.preventDefault();
            if (text.trim()) submit(text.trim());
            else search();
          }}
        >
          <div className="between edition-picker">
            <h2>Search the rulebook</h2>
            <select
              aria-label="Rulebook edition"
              value={edition}
              onChange={(e) => setEdition(e.target.value as Edition)}
            >
              {editions.map((year) => (
                <option key={year}>{year}</option>
              ))}
            </select>
          </div>
          <div className="search">
            <Search />
            <textarea
              rows={2}
              aria-label="Football question"
              value={text}
              onChange={(e) => setText(e.target.value)}
              maxLength={600}
              placeholder="Try “Can you be offside from a throw-in?”"
              onKeyDown={(e) => {
                if (
                  e.key === 'Enter' &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  e.currentTarget.form?.requestSubmit();
                }
              }}
            />
          </div>
          <div className="actions">
            <button className="primary">
              <Search />
              {text.trim() ? 'Ask RefBot' : 'Find a ruling'}
            </button>
            <button
              type="button"
              className="soft"
              onClick={() =>
                open(examples[Math.floor(Math.random() * examples.length)])
              }
            >
              <Shuffle />
              Surprise me
            </button>
          </div>
          <div className="fine">
            {text.trim() ? (
              <>
                <button type="button" onClick={search}>
                  {filtered.length
                    ? filtered.length +
                      ' matching example' +
                      (filtered.length === 1 ? '' : 's')
                    : 'Browse examples'}
                </button>{' '}
                · Submit to ask live.
              </>
            ) : (
              'Browse examples or type your own question for a live answer.'
            )}
          </div>
        </form>
      </div>
      <div className="panel">
        <div className="title">
          Common questions
          <button onClick={() => browse('')}>
            View all <ArrowRight />
          </button>
        </div>
        {featured.map((x) => (
          <Card key={x.title} r={x.ruling} title={x.title} open={open} />
        ))}
        <button className="topic" onClick={() => browse('')}>
          <BookOpen />
          Browse all {examples.length} questions
          <ArrowRight />
        </button>
      </div>
    </div>
  );
}

export function Answer({
  r,
  back,
  save,
  saved,
  browse,
  retry,
  follow,
}: {
  r: Ruling;
  back: () => void;
  save: () => void;
  saved: boolean;
  browse: () => void;
  retry: () => void;
  follow: (text: string) => void;
}) {
  const [followUp, setFollowUp] = useState('');
  const error = r.status === 'service_error';
  const label = error
    ? 'Service unavailable'
    : r.status === 'unsupported'
      ? 'Insufficient evidence'
      : r.mode === 'live'
        ? 'Live answer'
        : 'Example ruling';
  return (
    <div className="page">
      <div className="between">
        <button onClick={back}>
          <ArrowLeft />
          Back
        </button>
        {r.status === 'answered' && (
          <button
            className={'soft ' + (saved ? 'saved' : '')}
            aria-pressed={saved}
            onClick={save}
          >
            <Star />
            {saved ? 'Saved' : 'Save'}
          </button>
        )}
      </div>
      {!!r.history?.length && (
        <details>
          <summary>Earlier questions</summary>
          <ol>
            {r.history.map((q, i) => (
              <li key={i}>{q}</li>
            ))}
          </ol>
        </details>
      )}
      <h1>{r.question}</h1>
      <div className="bar">
        {label} · {r.edition ?? 'IFAB 2024/25'}
      </div>
      <div className="panel">
        <div className="answer" role="status">
          {r.answer}
        </div>
        <Evidence r={r} />
      </div>
      {r.status === 'answered' && (
        <form
          className="ask panel"
          onSubmit={(e) => {
            e.preventDefault();
            if (followUp.trim()) follow(followUp.trim());
          }}
        >
          <h2>Ask a follow-up</h2>
          <div className="search">
            <input
              maxLength={600}
              aria-label="Follow-up question"
              value={followUp}
              onChange={(e) => setFollowUp(e.target.value)}
              placeholder="What if the situation changes?"
            />
          </div>
          <div className="actions">
            <button className="primary" disabled={!followUp.trim()}>
              Ask RefBot <ArrowRight />
            </button>
          </div>
          <small className="fine">
            Live answers use up to two earlier questions and a fresh rulebook
            search.
          </small>
        </form>
      )}
      <div className="actions">
        <button className="soft" onClick={browse}>
          <BookOpen />
          Browse examples
        </button>
        {error && (
          <button className="soft" onClick={retry}>
            Retry
          </button>
        )}
      </div>
    </div>
  );
}

export function Evidence({ r }: { r: Ruling }) {
  return (
    <>
      {' '}
      {r.sources.map((source) => (
        <div className="cite" key={source.number}>
          <b>
            {r.mode === 'live' && 'Source ' + source.number + ' · '}
            {source.law} {source.section}
          </b>
          {source.pages.map((p, i) => (
            <div key={i}>
              <a href={p.pdf_url} target="_blank" rel="noreferrer">
                PDF page {p.physical_page} ↗
              </a>
              <blockquote>{p.excerpt}</blockquote>
            </div>
          ))}
        </div>
      ))}
    </>
  );
}
