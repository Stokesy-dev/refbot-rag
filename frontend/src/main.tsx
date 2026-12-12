import { StrictMode, useEffect, useState } from 'react';
import type { FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

type Page = { physical_page: number; excerpt: string; pdf_url: string };
type Source = { number: number; law: string; section: string; pages: Page[] };
type Result = {
  mode: 'live' | 'sample';
  status: 'answered' | 'unsupported' | 'service_error';
  answer: string;
  sources: Source[];
};
type Sample = Result & { question: string };
type ResponseView = { question: string; result: Result };

const noConnection: Result = {
  mode: 'live',
  status: 'service_error',
  answer: 'The rulebook service could not be reached. Please try again.',
  sources: [],
};

function AnswerPanel({ response }: { response: ResponseView }) {
  const { question, result } = response;
  const label = result.status === 'unsupported' ? 'Insufficient evidence'
    : result.status === 'service_error' ? 'Service error'
    : result.mode === 'sample' ? 'Sample answer' : 'Live answer';

  return (
    <section className="answer-panel" aria-label="RefBot response">
      <p className="answer-label" data-status={result.status}>{label}{result.mode === 'sample' && result.status !== 'answered' ? ' · Sample' : ''}</p>
      <h2>{question}</h2>
      <p className="answer-text">{result.answer}</p>
      {result.sources.length > 0 && (
        <section className="evidence" aria-label="Supporting excerpts">
          <h3>Supporting excerpts</h3>
          {result.sources.map(source => (
            <details key={source.number}>
              <summary>
                <span>Source {source.number} · {source.law}</span>
                <span>Physical PDF {source.pages.length === 1 ? 'page' : 'pages'} {source.pages.map(page => page.physical_page).join(', ')}</span>
              </summary>
              {source.section !== 'Preamble' && <p className="section-name">{source.section}</p>}
              {source.pages.map((page, index) => (
                <div className="page-excerpt" key={`${page.physical_page}-${index}`}>
                  <a href={page.pdf_url} target="_blank" rel="noreferrer">Open physical PDF page {page.physical_page} ↗</a>
                  <blockquote>{page.excerpt}</blockquote>
                </div>
              ))}
            </details>
          ))}
        </section>
      )}
    </section>
  );
}

function App() {
  const [question, setQuestion] = useState('');
  const [response, setResponse] = useState<ResponseView>();
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sampleError, setSampleError] = useState(false);
  const [sampleAttempt, setSampleAttempt] = useState(0);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/samples', { signal: controller.signal }).then(async res => {
      if (!res.ok) throw new Error('Samples unavailable');
      const data: Sample[] = await res.json();
      if (!controller.signal.aborted) setSamples(data);
    }).catch(() => {
      if (!controller.signal.aborted) setSampleError(true);
    });
    return () => controller.abort();
  }, [sampleAttempt]);

  const firstSample = samples[0];
  const displayedResponse = response ?? (!loading && firstSample
    ? { question: firstSample.question, result: firstSample }
    : undefined);

  async function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const submitted = question.trim();
    if (!submitted || loading) return;
    setLoading(true);
    setResponse(undefined);
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: submitted }),
      });
      const result: Result = await res.json();
      setResponse({ question: submitted, result: !res.ok && result.status !== 'service_error' ? noConnection : result });
    } catch {
      setResponse({ question: submitted, result: noConnection });
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="masthead">
        <div className="brand"><span className="brand-mark" aria-hidden="true">R</span>RefBot</div>
        <a href="/api/rulebook.pdf" target="_blank" rel="noreferrer">Open rulebook ↗</a>
      </header>
      <section className="intro">
        <p className="edition">IFAB 2024/25</p>
        <h1>What do the<br className="title-break" /> Laws say?</h1>
        <p className="intro-copy">Try a sample to see an answer and open its supporting passage in the rulebook.</p>
      </section>

      <section className="samples" aria-labelledby="sample-title">
        <h2 id="sample-title">Sample Q&A</h2>
        <p>Prewritten answers with sources from the 2024/25 rulebook.</p>
        <div className="sample-buttons">
          {samples.map(sample => (
            <button key={sample.question} type="button" disabled={loading}
              aria-pressed={displayedResponse?.result.mode === 'sample' && displayedResponse.question === sample.question}
              onClick={() => setResponse({ question: sample.question, result: sample })}>
              {sample.question}
            </button>
          ))}
          {sampleError && <button type="button" onClick={() => { setSampleError(false); setSampleAttempt(attempt => attempt + 1); }}>Retry samples</button>}
        </div>
      </section>
      <details className="live-question">
        <summary>Ask a live question</summary>
        <form className="question-form" onSubmit={ask}>
          <label htmlFor="question">Your question</label>
          <textarea id="question" name="question" value={question} onChange={event => setQuestion(event.target.value)}
            placeholder="When can a goalkeeper handle the ball?" rows={2} required maxLength={600} disabled={loading} />
          <button className="primary" type="submit" disabled={loading || !question.trim()}>
            {loading ? 'Checking rulebook…' : 'Ask RefBot'}
          </button>
        </form>
      </details>
      <div aria-live="polite" aria-busy={loading}>
        {loading && <p className="loading" role="status">Searching the 2024/25 rulebook…</p>}
        {displayedResponse && <AnswerPanel key={`${displayedResponse.result.mode}-${displayedResponse.question}`} response={displayedResponse} />}
      </div>
    </main>
  );
}

// Prototype only. Compare a reader, split view and trace explorer against saved runs.
if (import.meta.env.DEV && new URLSearchParams(location.search).has('variant')) {
  location.replace('/inspector.prototype.html' + location.search);
} else {
  createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
}
