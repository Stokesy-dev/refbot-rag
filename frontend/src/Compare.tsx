import { useEffect, useRef, useState } from 'react';
import { Evidence } from './Question';
import { ask, editions, type Ruling } from './rulings';

type Example = { id: string; question: string; rulings: Ruling[] };

export function Compare() {
  const [examples, setExamples] = useState<Example[]>([]);
  const [loadError, setLoadError] = useState(false);
  const [question, setQuestion] = useState('');
  const [heading, setHeading] = useState('');
  const [results, setResults] = useState<Ruling[]>([]);
  const [waiting, setWaiting] = useState(false);
  const request = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/comparisons', { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error('Comparison examples unavailable');
        return response.json();
      })
      .then(setExamples)
      .catch(() => {
        if (!controller.signal.aborted) setLoadError(true);
      });
    return () => {
      controller.abort();
      request.current?.abort();
    };
  }, []);

  function stop() {
    request.current?.abort();
    setWaiting(false);
  }
  async function compare(text: string) {
    stop();
    const controller = new AbortController();
    request.current = controller;
    setHeading(text);
    setResults([]);
    setWaiting(true);
    for (const edition of editions) {
      const ruling = await ask(text, controller.signal, [], undefined, edition);
      if (controller.signal.aborted) return;
      setResults((previous) => [...previous, ruling]);
    }
    setWaiting(false);
  }

  return (
    <div className="comparison">
      <h1>Compare editions</h1>
      <p>
        Read the 2024/25 and 2025/26 rulings side by side, with evidence from
        each rulebook.
      </p>
      <div className="actions" aria-label="Example comparisons">
        {examples.map((example) => (
          <button
            className="soft"
            key={example.id}
            onClick={() => {
              stop();
              setHeading(example.question);
              setResults(example.rulings);
            }}
          >
            {example.question}
          </button>
        ))}
      </div>
      {loadError && <p role="status">Example comparisons are unavailable.</p>}
      <form
        className="ask panel"
        onSubmit={(event) => {
          event.preventDefault();
          if (question.trim()) void compare(question.trim());
        }}
      >
        <label htmlFor="compare-question">Compare your own question</label>
        <div className="search">
          <input
            id="compare-question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            maxLength={600}
            placeholder="Ask the same question without a season name"
            required
          />
        </div>
        <div className="actions">
          <button className="primary" disabled={waiting || !question.trim()}>
            Compare rulings
          </button>
          {waiting && (
            <button className="soft" type="button" onClick={stop}>
              Cancel
            </button>
          )}
        </div>
      </form>
      {heading && <h2>{heading}</h2>}
      <div className="comparison-grid" aria-live="polite">
        {results.map((ruling) => (
          <section className="panel" key={ruling.edition}>
            <h3 className="title">{ruling.edition}</h3>
            <p className="answer">{ruling.answer}</p>
            <Evidence r={ruling} />
          </section>
        ))}
      </div>
      {waiting && (
        <p role="status">Checking IFAB {editions[results.length]}…</p>
      )}
    </div>
  );
}
