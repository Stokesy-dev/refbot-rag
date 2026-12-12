import { useState, useEffect, useRef } from 'react';
import { ArrowRight, RotateCcw } from 'lucide-react';
import { Evidence } from './Question';
import { examples } from './rulings';

const scenarios = [
  {
    id: '20',
    reason:
      'The holding continued into the penalty area, so the restart is a penalty kick.',
    play: 'A defender grabs a striker’s shirt outside the penalty area. The defender keeps holding as both enter the box. You stop play. What’s the restart?',
    choices: [
      'Direct free kick outside the box',
      'Penalty kick',
      'Indirect free kick inside the box',
    ],
    correct: 1,
  },
  {
    id: '23',
    reason:
      'A throw-in cannot score directly. If it enters the thrower’s own goal untouched, the opponents get a corner.',
    play: 'A player throws the ball back to their keeper. It goes straight into their own goal without a touch. Your call?',
    choices: [
      'Corner to the opponents',
      'Goal to the opponents',
      'Retake the throw-in',
    ],
    correct: 0,
  },
  {
    id: '13',
    reason:
      'Receiving the ball directly from a throw-in is an exception to the offside rule.',
    play: 'An attacker stands beyond the second-last defender and receives the ball directly from a teammate’s throw-in. What do you do?',
    choices: [
      'Award an indirect free kick',
      'Order a retake',
      'Allow play to continue',
    ],
    correct: 2,
  },
  {
    id: '15',
    reason:
      'A reckless tackle requires a caution. This player has no previous yellow card.',
    play: 'A player with no previous cautions makes a reckless tackle. There is no other offence. What disciplinary action do you take?',
    choices: ['Verbal warning', 'Yellow card', 'Red card'],
    correct: 1,
  },
  {
    id: '08',
    reason:
      'The ball went directly into goal after touching a match official. The goal does not count.',
    play: 'During open play a shot strikes you, the referee, and goes directly into the goal. How do you restart?',
    choices: ['Kick-off after awarding the goal', 'Goal kick', 'Dropped ball'],
    correct: 2,
  },
  {
    id: '04',
    reason:
      'Players must remove jewellery. Covering earrings with tape is not permitted.',
    play: 'During equipment inspection a player offers to tape over their earrings. What should you require?',
    choices: [
      'Remove the earrings',
      'Cover them with tape',
      'Get permission from the captain',
    ],
    correct: 0,
  },
  {
    id: '24',
    reason:
      'The ball is in play once kicked and clearly moving. It need not leave the penalty area.',
    play: 'At a goal kick the ball is kicked and clearly moves to a teammate inside the penalty area. When is it in play?',
    choices: [
      'Only after leaving the area',
      'As soon as it is kicked and clearly moves',
      'Only after a second touch',
    ],
    correct: 1,
  },
  {
    id: '25',
    reason:
      'The corner flagpost must stay in place, even if it restricts the run-up.',
    play: 'The corner taker wants to pull out the flagpost to get a longer run-up. What do you tell them?',
    choices: [
      'Leave it in place',
      'Remove it until the kick is taken',
      'Move it outside the corner arc',
    ],
    correct: 0,
  },
].map((s) => {
  const ruling = examples.find((x) => x.exampleId === s.id);
  if (!ruling) throw Error('Missing scenario evidence ' + s.id);
  return { ...s, ruling };
});

export function Practice() {
  const [round, setRound] = useState(scenarios);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<number[]>([]);
  const missed = round.filter(
    (s, i) => i < answers.length && s.correct !== answers[i],
  );
  const score = answers.length - missed.length;
  const current = round[index];
  const pick = answers[index];
  const heading = useRef<HTMLHeadingElement>(null);
  const feedback = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (pick === undefined) heading.current?.focus();
    else feedback.current?.focus();
  }, [index, pick, round]);
  function restart(next: typeof scenarios) {
    setRound(next);
    setAnswers([]);
    setIndex(0);
    window.scrollTo(0, 0);
  }
  if (!current)
    return (
      <div className="page">
        <div className="bar">Referee practice · Round complete</div>
        <h1 ref={heading} tabIndex={-1}>
          {score} of {round.length} correct
        </h1>
        <p>
          {missed.length
            ? 'Try the situations you missed again.'
            : 'You got every call right.'}
        </p>
        <div className="actions">
          {missed.length > 0 && (
            <button className="primary" onClick={() => restart(missed)}>
              <RotateCcw />
              Retry missed calls ({missed.length})
            </button>
          )}
          <button className="soft" onClick={() => restart(scenarios)}>
            Start over
          </button>
        </div>
      </div>
    );
  return (
    <div className="page practice">
      <div className="between">
        <div className="bar">
          Referee practice · {index + 1} / {round.length}
        </div>
        <b>{score} correct</b>
      </div>
      <progress
        value={answers.length}
        max={round.length}
        aria-label="Calls made"
      />
      <h1 ref={heading} tabIndex={-1}>
        {current.play}
      </h1>
      <div className="stack">
        {current.choices.map((choice, i) => (
          <button
            key={current.id + choice}
            className="soft option"
            disabled={pick !== undefined}
            data-state={
              pick === undefined
                ? ''
                : i === current.correct
                  ? 'correct'
                  : i === pick
                    ? 'incorrect'
                    : ''
            }
            onClick={() => setAnswers([...answers, i])}
          >
            <b>{'ABC'[i]}</b>
            {choice}
          </button>
        ))}
      </div>
      {pick !== undefined && (
        <>
          <div className="panel">
            <div className="answer" role="status" ref={feedback} tabIndex={-1}>
              {pick === current.correct
                ? 'Correct call.'
                : 'Correct call: ' + current.choices[current.correct] + '.'}
              <p>{current.reason}</p>
            </div>
            <details>
              <summary>Read the rule · {current.ruling.sources[0].law}</summary>
              <Evidence r={current.ruling} />
            </details>
          </div>
          <div className="actions">
            <button
              className="primary"
              onClick={() => {
                setIndex(index + 1);
                window.scrollTo(0, 0);
              }}
            >
              {index === round.length - 1 ? 'See results' : 'Next situation'}
              <ArrowRight />
            </button>
          </div>
        </>
      )}
      <p className="fine">
        IFAB 2024/25 · Practice resets when you leave this page.
      </p>
    </div>
  );
}
