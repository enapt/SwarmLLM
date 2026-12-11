export const meta = {
  name: 'design-debate',
  description: 'Two Fable design-debaters argue a design question in turn (one at a time) over a shared facts pack; an Opus judge returns the verdict',
  whenToUse: 'A design decision with two credible approaches, above all split speed and placement. Args: the question in prose (name the two positions if you have them), or {question, positions:[a,b], facts, rounds, debaterModel, judgeModel}.',
  phases: [
    { title: 'Facts', detail: 'one Sonnet agent gathers the numbers both sides need', model: 'sonnet' },
    { title: 'Debate', detail: 'Fable debaters, strictly one at a time', model: 'fable' },
    { title: 'Judge', detail: 'verdict, live disagreements and the experiment that decides each', model: 'opus' },
  ],
}

// Why this shape (2026-12-11 audit): debates used to run as general-purpose agents, each starting near 64K
// tokens and re-exploring the repo. Here ONE cheap agent gathers the facts once, the Fable debaters reason over
// that pack (design-debater skips CLAUDE.md and carries the user's design constraints), and only the judge's
// verdict returns to the caller — the rounds stay in this run's journal. CLAUDE.md keeps Fable to one agent at
// a time, so every debate call is awaited before the next starts. Agent teams would let debaters message each
// other directly, but the docs put a team near 7x a session's tokens and it is off here (CLAUDE.md).
const A = typeof args === 'string' ? { question: args } : (args || {})
if (!A.question) throw new Error('design-debate needs a question: /design-debate <question>, or args {question}')
const ROUNDS = Math.max(1, Math.min(3, Number(A.rounds) || 2))
const DEBATER = A.debaterModel || 'fable'
const JUDGE = A.judgeModel || 'opus'

phase('Facts')
let facts = A.facts || ''
let positions = Array.isArray(A.positions) && A.positions.length === 2 ? A.positions : null
if (!facts || !positions) {
  const pack = await agent(
    `Prepare the shared FACTS PACK for a design debate in this repository. Question: ${A.question}\n\n` +
      `1. Gather the MEASURED numbers both sides will need — round-trip times between the core group's regions, ` +
      `per-forward times per model and card, acceptance rates, wire bandwidth, card memory — from docs/plans/, ` +
      `docs/invariants/, docs/DIAGNOSTICS.md and the memory files under ` +
      `/home/user/.claude/projects/-home-user-SwarmLLM/memory/ (fleet_core_1207.md, perf_*.md, design_maps.md). ` +
      `Every number carries its source (path:line) and date. Say which numbers you looked for and did not find.\n` +
      `2. ${positions ? 'The positions are given; return them unchanged.' : 'Propose the two most credible, GENUINELY different positions (if the question names them, use those). Not a strawman: each should be what a strong engineer would argue.'}\n` +
      `Keep the facts pack under ~1,200 words. Do not argue for either side.`,
    {
      label: 'facts pack', phase: 'Facts', model: 'sonnet', effort: 'medium',
      schema: {
        type: 'object',
        properties: {
          facts: { type: 'string' },
          position_a: { type: 'string' },
          position_b: { type: 'string' },
        },
        required: ['facts', 'position_a', 'position_b'],
      },
    },
  )
  if (!pack) throw new Error('design-debate: the facts-pack agent failed; pass {facts, positions} to skip it')
  facts = facts || pack.facts
  positions = positions || [pack.position_a, pack.position_b]
}
log(`A: ${positions[0].slice(0, 140)}`)
log(`B: ${positions[1].slice(0, 140)}`)

phase('Debate')
const speak = (who, round, prompt) =>
  agent(prompt, { label: `${who} round ${round}`, phase: 'Debate', agentType: 'design-debater', model: DEBATER })
const header = `QUESTION: ${A.question}\n\nFACTS PACK (shared by both sides):\n${facts}\n\n`
let a = await speak('A', 1, `${header}ROUND 1 of ${ROUNDS}. Argue FOR this position: ${positions[0]}`)
let b = await speak('B', 1, `${header}ROUND 1 of ${ROUNDS}. Argue FOR this position: ${positions[1]}`)
if (!a || !b) return `design-debate: a round-1 debater failed (A ${a ? 'ok' : 'failed'}, B ${b ? 'ok' : 'failed'}).\n\nA:\n${a || ''}\n\nB:\n${b || ''}`
for (let r = 2; r <= ROUNDS; r++) {
  const a2 = await speak('A', r, `${header}ROUND ${r} of ${ROUNDS}. Your previous design:\n${a}\n\nThe other side's latest:\n${b}\n\nAttack its weakest load-bearing assumption with a number, concede what holds, and revise your design.`)
  if (a2) a = a2
  const b2 = await speak('B', r, `${header}ROUND ${r} of ${ROUNDS}. Your previous design:\n${b}\n\nThe other side's latest (already revised after critiquing yours):\n${a}\n\nAttack its weakest load-bearing assumption with a number, concede what holds, and revise your design.`)
  if (b2) b = b2
  if (!a2 || !b2) log(`Round ${r}: ${!a2 ? 'A' : ''}${!a2 && !b2 ? ' and ' : ''}${!b2 ? 'B' : ''} failed; the previous version stands`)
}

phase('Judge')
const verdict = await agent(
  `${header}You are the JUDGE of this debate, not a voice in it: ignore the "Return" section of your agent ` +
    `instructions and return what is asked below. Weigh both final designs against the constraints in your ` +
    `instructions and against the facts pack; check any number that decides the verdict.\n\n` +
    `FINAL DESIGN A:\n${a}\n\nFINAL DESIGN B:\n${b}\n\n` +
    `Return, under ~900 words:\n- **Verdict** — A, B, or a merged design (say exactly what is taken from each)\n` +
    `- **Expected speed and per-node load** of the verdict, with the arithmetic and its sources\n` +
    `- **Where they agree**\n- **Live disagreements** — each with the cheapest experiment that decides it\n` +
    `- **Next step** — the first concrete change or measurement\n- **Risks** the debate did not cover`,
  { label: 'judge', phase: 'Judge', agentType: 'design-debater', model: JUDGE, effort: 'high' },
)
return verdict || `design-debate: the judge failed. Final designs:\n\nA:\n${a}\n\nB:\n${b}`
