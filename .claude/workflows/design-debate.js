export const meta = {
  name: 'design-debate',
  description: 'Two independent design drafts from different strong models (Fable + Opus by default) over one facts pack, an optional critique pass on an explicit rubric, then a judge scores the anonymised drafts',
  whenToUse: 'A design decision with more than one credible approach. Args: the question in prose (name positions if you have them), or {question, positions:[a,b], facts, models:[m1,m2], judgeModel, critique, rubric}. Fable is for split-speed and placement design; for anything else pass models ["opus","sonnet"].',
  phases: [
    { title: 'Facts', detail: 'a lean Explore agent gathers the measured numbers once', model: 'sonnet' },
    { title: 'Draft', detail: 'two independent drafts from different models; neither sees the other' },
    { title: 'Critique', detail: 'optional, one pass: each draft scored on the rubric by the other voice' },
    { title: 'Judge', detail: 'anonymised drafts scored on the rubric', model: 'opus' },
  ],
}

// Shape chosen on evidence (research-team run 2026-12-11, memory model_routing.md § 8): at matched compute,
// independent drafts plus a judge or vote match or beat multi-round debate (Zhang 2025 arXiv 2502.08788; Choi 2025
// arXiv 2508.17536); each added round raises correct-to-wrong flips and a second voice that sees the first anchors on
// it (Wynn 2025 arXiv 2509.05396); different models of similar strength add the diversity that pays; a critic or
// judge needs explicit criteria or it approves anything (Anthropic, multi-agent research system). So: drafts are
// independent and from two models, critique is at most ONE pass on a rubric and never a rewrite, and the judge
// sees the drafts anonymised. CLAUDE.md allows one Fable/Mythos agent at a time: two scarce models run one after
// the other. Only the verdict returns to the caller; drafts and critiques stay in this run's journal.
const A = typeof args === 'string' ? { question: args } : (args || {})
if (!A.question) throw new Error('design-debate needs a question: /design-debate <question>, or args {question}')
const MODELS = Array.isArray(A.models) && A.models.length === 2 ? A.models : ['fable', 'opus']
const JUDGE = A.judgeModel || 'opus'
const POSITIONS = Array.isArray(A.positions) && A.positions.length === 2 ? A.positions : null
const RUBRIC = A.rubric || [
  '1. Speed: can one reply reach 20-30 tok/s on the core group? Show the arithmetic from sourced inputs.',
  '2. Per-node load as N grows (3, 10, 100): does each node carry less as the swarm grows?',
  '3. Whole-model copy needed anywhere? (Disqualifying.)',
  '4. Cards first: any processor share while an all-card cover exists?',
  '5. Evidence: are the load-bearing numbers MEASURED and sourced, or estimates?',
  '6. The first falsifying experiment: how cheap, and how decisive?',
].join('\n')
const scarce = (m) => /fable|mythos/i.test(m)
// Run two calls together unless both are scarce models (then one after the other).
const both = async (f0, f1) => (scarce(MODELS[0]) && scarce(MODELS[1]) ? [await f0(), await f1()] : parallel([f0, f1]))

phase('Facts')
let facts = A.facts || ''
if (!facts) {
  const pack = await agent(
    `Prepare a FACTS PACK for a design discussion. Question: ${A.question}\n\nGather the MEASURED numbers a designer ` +
      `needs — round trips between the core group's regions, per-forward times per model and card, acceptance ` +
      `rates, wire bandwidth, card memory, or whatever this question turns on — from docs/plans/, docs/invariants/, ` +
      `docs/DIAGNOSTICS.md and the memory files under /home/user/.claude/projects/-home-user-SwarmLLM/memory/ ` +
      `(fleet_core_1207.md, perf_*.md, design_maps.md). Every number carries its source (path:line) and date; say ` +
      `which numbers you looked for and did not find. Under ~1,200 words. Do not argue for any design.`,
    {
      label: 'facts pack', phase: 'Facts', agentType: 'Explore', model: 'sonnet', effort: 'medium',
      schema: { type: 'object', properties: { facts: { type: 'string' } }, required: ['facts'] },
    },
  )
  if (!pack) throw new Error('design-debate: the facts-pack agent failed; pass {facts} to skip it')
  facts = pack.facts
}

phase('Draft')
const header = `QUESTION: ${A.question}\n\nFACTS PACK (reference data):\n${facts}\n\n`
const draftPrompt = (i) =>
  `${header}ROLE: DRAFT. Write your own best design for the question, independently — no other draft exists for you.` +
  (POSITIONS ? `\nArgue FOR this position: ${POSITIONS[i]}` : '') +
  `\nIt will be judged on this rubric:\n${RUBRIC}`
const drafts = await both(
  () => agent(draftPrompt(0), { label: `draft 1 (${MODELS[0]})`, phase: 'Draft', agentType: 'design-debater', model: MODELS[0] }),
  () => agent(draftPrompt(1), { label: `draft 2 (${MODELS[1]})`, phase: 'Draft', agentType: 'design-debater', model: MODELS[1] }),
)
const ok = drafts.map(Boolean)
if (!ok[0] && !ok[1]) throw new Error('design-debate: both drafts failed')
if (!ok[0] || !ok[1]) log(`Draft ${ok[0] ? 2 : 1} failed; the judge sees one draft`)

let critiques = [null, null]
if (A.critique && ok[0] && ok[1]) {
  phase('Critique')
  const critiquePrompt = (other) =>
    `${header}ROLE: CRITIQUE. Score the draft below on each rubric line (one sentence each, with a number where ` +
    `one exists), then name its single weakest LOAD-BEARING assumption and the number that breaks it. Do not ` +
    `rewrite it and do not propose your own design. Under ~400 words.\nRUBRIC:\n${RUBRIC}\n\nDRAFT:\n${other}`
  // Each voice critiques the OTHER model's draft.
  critiques = await both(
    () => agent(critiquePrompt(drafts[1]), { label: `critique of 2 (${MODELS[0]})`, phase: 'Critique', agentType: 'design-debater', model: MODELS[0] }),
    () => agent(critiquePrompt(drafts[0]), { label: `critique of 1 (${MODELS[1]})`, phase: 'Critique', agentType: 'design-debater', model: MODELS[1] }),
  )
}

phase('Judge')
// Anonymised: the judge is told neither which model wrote a draft nor which model it is itself.
const shown = [0, 1]
  .filter((i) => ok[i])
  .map((i, n) => `DESIGN ${n + 1}:\n${drafts[i]}` + (critiques[1 - i] ? `\n\nCRITIQUE OF DESIGN ${n + 1}:\n${critiques[1 - i]}` : ''))
  .join('\n\n')
const verdict = await agent(
  `${header}ROLE: JUDGE. Score each design below on every rubric line, then decide. Check any number the verdict ` +
    `turns on.\nRUBRIC:\n${RUBRIC}\n\n${shown}\n\nReturn, under ~900 words:\n` +
    `- **Scores** — each design on each rubric line, one line each\n` +
    `- **Verdict** — one design, or a merged one (say exactly what is taken from each)\n` +
    `- **Expected result** of the verdict, with its arithmetic and sources\n` +
    `- **Open questions** — each with the cheapest experiment that settles it\n` +
    `- **Next step** — the first concrete change or measurement\n- **Risks** the drafts did not cover`,
  { label: 'judge', phase: 'Judge', agentType: 'design-debater', model: JUDGE, effort: 'high' },
)
if (!verdict) return `design-debate: the judge failed.\n\n${shown}`
return `${verdict}\n\n— design-debate: drafts by ${MODELS.join(' + ')}${A.critique ? ', one critique pass' : ''}, judge ${JUDGE}; ` +
  `drafts and critiques are in this run's journal.jsonl.`
