import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

import questions from '../eval/questions.json' with { type: 'json' };
import metadata from '../data/index/semantic/chunks_metadata.json' with { type: 'json' };

function normalize(s: string) {
  return s.normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim();
}

const spans = metadata.chunks.flatMap((c) => c.spans);
const examples = questions
  .filter((q) => q.evidence.length)
  .map((q) => ({
    id: q.id,
    question: q.question,
    expected: q.expected,
    evidence: q.evidence.map((e) => {
      const passage = spans
        .filter(
          (s) =>
            s.page_number === e.page &&
            e.excerpts.every((x) => normalize(s.text).includes(normalize(x))),
        )
        .sort((a, b) => a.text.length - b.text.length)[0];
      if (!passage)
        throw new Error('Missing rulebook evidence for example ' + q.id);
      return { page: e.page, rule: e.rule, excerpt: passage.text };
    }),
  }));

export default defineConfig({
  define: { __EXAMPLES__: JSON.stringify(examples) },
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
});
