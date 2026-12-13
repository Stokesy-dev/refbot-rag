declare const __EXAMPLES__: {
  id: string;
  question: string;
  expected: string;
  evidence: { page: number; rule: string; excerpt: string }[];
}[];
import {
  Shirt,
  Users,
  Clock3,
  Flag,
  Goal,
  ScanLine,
  Square,
  Video,
} from 'lucide-react';

export const topics = [
  { name: 'Pitch & equipment', icon: Shirt, color: '#b3bcfd', laws: [1, 4] },
  { name: 'Players', icon: Users, color: '#ffb09f', laws: [3] },
  { name: 'Match time', icon: Clock3, color: '#cee79a', laws: [7] },
  { name: 'Restarts', icon: Flag, color: '#ddc5fc', laws: [8, 9, 15, 16, 17] },
  { name: 'Penalties', icon: Goal, color: '#f9df87', laws: [10, 14] },
  { name: 'Offside', icon: ScanLine, color: '#f8b9d0', laws: [11] },
  { name: 'Fouls & cards', icon: Square, color: '#90dafa', laws: [12, 13] },
  { name: 'VAR', icon: Video, color: '#aae4c4', laws: [0] },
];
export const editions = ['2024/25', '2025/26'] as const;
export type Edition = (typeof editions)[number];

export type Ruling = {
  edition?: string;
  history?: string[];
  exampleId?: string;
  question: string;
  answer: string;
  status: 'answered' | 'unsupported' | 'service_error';
  mode: 'sample' | 'live';
  sources: {
    number: number;
    law: string;
    section: string;
    pages: { physical_page: number; excerpt: string; pdf_url: string }[];
  }[];
};
export function topicFor(r: Ruling) {
  const rule = r.sources[0]?.law ?? '';
  const law = rule.startsWith('VAR protocol')
    ? 0
    : Number(rule.match(/^Law (\d+)/)?.[1]);
  return topics.find((t) => t.laws.includes(law));
}
export const examples: Ruling[] = __EXAMPLES__.map((x) => ({
  exampleId: x.id,
  question: x.question,
  answer: x.expected,
  status: 'answered',
  mode: 'sample',
  sources: x.evidence.map((e, i) => ({
    number: i + 1,
    law: e.rule,
    section: '',
    pages: [
      {
        physical_page: e.page,
        excerpt: e.excerpt,
        pdf_url: '/api/rulebook.pdf#page=' + e.page,
      },
    ],
  })),
}));
const common: Record<string, string> = {
  '13': 'Can you be offside from a throw-in?',
  '17': 'Does accidental handball rule out a goal?',
  '16': 'Can a keeper pick up a backpass?',
  '22': 'Where can the keeper stand at a penalty?',
  '26': 'Who makes the final VAR decision?',
  '08': 'What if the ball goes in off the referee?',
};
export const featured = ['13', '17', '16', '22', '26', '08'].flatMap((id) => {
  const ruling = examples.find((x) => x.exampleId === id);
  return ruling ? [{ title: common[id], ruling }] : [];
});
export function matches(list: Ruling[], term: string) {
  const words = term
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(
      (w) =>
        w &&
        !/^(can|the|from|a|in|of|an|is|to|what|do|you|i|it|for|when|if|does|be|on)$/.test(
          w,
        ),
    );
  return list.filter((r) => {
    const text = [
      r.question,
      ...(r.history ?? []),
      r.answer,
      topicFor(r)?.name,
      r.sources[0]?.law,
      featured.find((x) => x.ruling === r)?.title,
    ]
      .join(' ')
      .toLowerCase();
    return words.every((w) => text.includes(w));
  });
}
export type AnswerStage = 'retrieving' | 'checking';

export async function ask(
  question: string,
  signal: AbortSignal,
  history: string[] = [],
  onProgress: (stage: AnswerStage) => void = () => {},
  edition: Edition = editions[0],
): Promise<Ruling> {
  try {
    const response = await fetch('/api/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        history,
        ...(edition === editions[1] ? { edition } : {}),
      }),
      signal,
    });
    if (!response.ok || !response.body) throw new Error();
    const reader = response.body
      .pipeThrough(new TextDecoderStream())
      .getReader();
    try {
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) throw new Error('Answer stream ended early');
        buffer += value;
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (
            event.type === 'progress' &&
            ['retrieving', 'checking'].includes(event.stage)
          ) {
            onProgress(event.stage);
          } else if (event.type === 'result') {
            const data = event.result;
            if (
              !data ||
              typeof data.answer !== 'string' ||
              !Array.isArray(data.sources)
            ) {
              throw new Error('Invalid answer');
            }
            return { ...data, question, history, mode: 'live' };
          }
        }
      }
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  } catch {
    return {
      question,
      history,
      answer:
        'Could not reach RefBot. Please try again or browse the examples.',
      edition: 'IFAB ' + edition,
      status: 'service_error',
      mode: 'live',
      sources: [],
    };
  }
}
