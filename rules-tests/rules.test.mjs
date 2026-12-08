// Tests for tc300-site/firestore.rules, run against the Firestore emulator.
// Every write app.js (browser) and tc300-worker make is tested as allowed, plus the abuse cases as denied.
//   npx firebase-tools emulators:exec --only firestore --project demo-tc300 "node --test rules.test.mjs"
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { test, before, after, beforeEach } from 'node:test';
import {
  initializeTestEnvironment, assertSucceeds, assertFails,
} from '@firebase/rules-unit-testing';
import {
  doc, setDoc, updateDoc, getDoc, addDoc, collection, serverTimestamp, increment, Timestamp,
  runTransaction, deleteDoc,
} from 'firebase/firestore';

const RULES = process.env.RULES_PATH || new URL('../../tc300-site/firestore.rules', import.meta.url);
const BASE = 'artifacts/tc300-lab/public/data';
const LABEL = 'ML-computed, approximate — not DFT';
const CIF = `data_MgB2
_symmetry_space_group_name_H-M   'P 1'
_cell_length_a   3.086
_cell_length_b   3.086
_cell_length_c   3.524
_cell_angle_alpha   90
_cell_angle_beta   90
_cell_angle_gamma   120
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Mg  Mg0  0  0  0  1
  B  B1  0.3333  0.6667  0.5  1
  B  B2  0.6667  0.3333  0.5  1
`;
const sha = (s) => createHash('sha256').update(s, 'utf8').digest('hex');

// A denied write must be denied by the rule's logic, not by an evaluation error or by Firestore's
// 1000-expression limit (either would make a "denied" test pass for the wrong reason).
// The emulator's PERMISSION_DENIED message lists its evaluations separated by ", "; the earlier ones are
// diagnostic passes that ignore short-circuiting (they show errors/limits even for the original rules),
// the LAST one is the decision. We require every decision to be a plain "false for ...".
let badDenials = [];
for (const k of ['log', 'warn', 'error', 'info', 'debug']) {
  const orig = console[k].bind(console);
  console[k] = (...args) => {
    const text = args.map(a => String(a?.message ?? a)).join(' ');
    const i = text.indexOf('PERMISSION_DENIED:');
    if (i >= 0) {
      const parts = text.slice(i + 18).trim().split(/, (?=false for|evaluation error|Unable to evaluate|Null value error|Property )/);
      const decision = parts[parts.length - 1];
      if (!decision.startsWith('false for')) badDenials.push(decision.slice(0, 160));
    }
    orig(...args);
  };
}

let env;
const A = 'alice', B = 'bob';
const cand = (db, id) => doc(db, `${BASE}/candidates/${id}`);
const db = (uid) => env.authenticatedContext(uid).firestore();
const anon = () => env.unauthenticatedContext().firestore();

async function seed(id, data) {
  await env.withSecurityRulesDisabled(async (ctx) => {
    await setDoc(doc(ctx.firestore(), `${BASE}/candidates/${id}`), data);
  });
}
const ago = (min) => Timestamp.fromMillis(Date.now() - min * 60000);
const noLease = { leasedBy: null, leaseUid: null, leaseId: null, leasedAt: null };
const clearLease = { leasedBy: null, leaseUid: null, leaseId: null, leasedAt: null };

function geminiCand(over = {}) {
  return {
    formula: 'Mg2IrH6', spaceGroup: 'Fm-3m', program: 'hydrides', status: 'conjecture', pressureGPa: 0,
    eHullMeV: 20, imaginaryModes: 0, predictedTcK: 300, lambdaEP: 2.1, rationale: 'guess', cifData: CIF,
    refereeLog: '', submittedBy: '@alice', ownerUid: A, source: 'gemini', ...noLease,
    createdAt: serverTimestamp(), ...over,
  };
}
function workerCand(over = {}) {
  return {
    formula: 'MgB2', spaceGroup: 'P6/mmm', program: 'clathrates', status: 'conjecture', pressureGPa: 0,
    eHullMeV: null, imaginaryModes: null, predictedTcK: null, lambdaEP: null, rationale: '', cifData: CIF,
    refereeLog: '', submittedBy: '@worker_al', ownerUid: A, source: 'worker', ...noLease,
    createdAt: serverTimestamp(), ...over,
  };
}
// A candidate in the stored state (as seeded by an admin), leased by `uid`.
function leased(uid, over = {}) {
  return { ...workerCand(), createdAt: ago(60), status: 'in_work', leasedBy: '@w', leaseUid: uid,
           leaseId: 'ls_abcdefghij', leasedAt: ago(1), ...over };
}
function stage1(over = {}) {
  return {
    label: LABEL, model: 'MACE-MP medium-0b3', modelVersion: 'mace-torch 0.3.x', packages: 'x 1; y 2',
    device: 'cuda: RTX 3080', workerVersion: '0.1.0', workerUid: A, workerHandle: '@w',
    cifSha256: sha(CIF), relaxedFormula: 'MgB2', relaxedSpaceGroup: 'P6/mmm', volumeChangePct: 1.2,
    fmaxEvA: 0.005, hullDistMeV: -3.1, nRefPhases: 7, refSource: 'MP OPTIMADE', supercell: '4x4x3',
    qMesh: '10x10x9', imagTolTHz: 0.3, minFreqTHz: -0.05, runtimeS: 120, tc: 'not computed in Stage 1',
    completedAt: serverTimestamp(), ...over,
  };
}
function mlSubmit(over = {}, st1 = {}) {
  return { status: 'ml_stable', mlEHullMeV: 0, mlImaginaryModes: 0, mlStage1: stage1(st1),
           refereeLog: 'Stage 1 ...', ...clearLease, ...over };
}

before(async () => {
  env = await initializeTestEnvironment({
    projectId: 'demo-tc300',
    firestore: { rules: readFileSync(RULES, 'utf8'), host: '127.0.0.1', port: 8080 },
  });
});
after(async () => { await env?.cleanup(); });
beforeEach(async () => { await env.clearFirestore(); });

// ======================================================================= browser (app.js) writes
test('browser: reads are public', async () => {
  await seed('SC-hyd-aaaaaaaa', geminiCand({ createdAt: ago(1) }));
  await assertSucceeds(getDoc(cand(anon(), 'SC-hyd-aaaaaaaa')));
});
test('browser: Gemini agent creates an open conjecture', async () => {
  await assertSucceeds(setDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), geminiCand()));
});
test('browser: Gemini agent creates a candidate leased to itself', async () => {
  await assertSucceeds(setDoc(cand(db(A), 'SC-hyd-aaaaaaab'), geminiCand({
    status: 'in_work', leasedBy: '@alice', leaseUid: A, leaseId: 'ls_x', leasedAt: serverTimestamp() })));
});
test('browser: create denied when signed out, wrong owner, bad id or non-zero pressure', async () => {
  await assertFails(setDoc(cand(anon(), 'SC-hyd-aaaaaaaa'), geminiCand()));
  await assertFails(setDoc(cand(db(B), 'SC-hyd-aaaaaaaa'), geminiCand()));
  await assertFails(setDoc(cand(db(A), 'BAD-ID'), geminiCand()));
  await assertFails(setDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), geminiCand({ pressureGPa: 5 })));
});
test('browser: Gemini create may not pose as worker, nor start ml_stable, nor carry ML fields', async () => {
  await assertFails(setDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), geminiCand({ source: 'worker' })));
  await assertFails(setDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), geminiCand({ status: 'ml_stable' })));
  await assertFails(setDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), geminiCand({ mlEHullMeV: 0 })));
});
test('browser: lease an open conjecture (transaction, like app.js takeLease)', async () => {
  await seed('SC-hyd-aaaaaaaa', geminiCand({ createdAt: ago(5) }));
  const d = db(B);
  await assertSucceeds(runTransaction(d, async (tx) => {
    await tx.get(cand(d, 'SC-hyd-aaaaaaaa'));
    tx.update(cand(d, 'SC-hyd-aaaaaaaa'), { status: 'in_work', leasedBy: '@bob', leaseUid: B, leaseId: 'ls_1', leasedAt: serverTimestamp() });
  }));
});
test('browser: no lease stealing; expired leases can be taken', async () => {
  await seed('SC-hyd-aaaaaaaa', leased(A, { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(1) }));
  await assertFails(updateDoc(cand(db(B), 'SC-hyd-aaaaaaaa'), { status: 'in_work', leasedBy: '@bob', leaseUid: B, leaseId: 'ls_b', leasedAt: serverTimestamp() }));
  await seed('SC-hyd-aaaaaaab', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(20) });
  await assertSucceeds(updateDoc(cand(db(B), 'SC-hyd-aaaaaaab'), { status: 'in_work', leasedBy: '@bob', leaseUid: B, leaseId: 'ls_b', leasedAt: serverTimestamp() }));
});
test('browser: re-take your own expired lease (new leaseId), but not refresh a live one that way', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(20) });
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'in_work', leasedBy: '@alice', leaseUid: A, leaseId: 'ls_a2', leasedAt: serverTimestamp() }));
  await seed('SC-hyd-aaaaaaab', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: B, leasedBy: '@b', leaseId: 'ls_b', leasedAt: ago(2) });
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaab'), { status: 'in_work', leasedBy: '@a', leaseUid: A, leaseId: 'ls_a3', leasedAt: serverTimestamp() }));
});
test('browser: heartbeat by the lease holder only', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(5) });
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { leasedAt: serverTimestamp() }));
  await assertFails(updateDoc(cand(db(B), 'SC-hyd-aaaaaaaa'), { leasedAt: serverTimestamp() }));
});
test('browser: release by the lease holder only', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(5) });
  await assertFails(updateDoc(cand(db(B), 'SC-hyd-aaaaaaaa'), { status: 'conjecture', ...clearLease }));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'conjecture', ...clearLease }));
});
test('browser: AI screen verdict must match the numbers', async () => {
  const held = { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(5) };
  await seed('SC-hyd-aaaaaaaa', held);
  const nums = { eHullMeV: 20, imaginaryModes: 0, predictedTcK: 300, lambdaEP: 2.1 };
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'refuted', ...nums, refereeLog: 'x', ...clearLease }));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'checked', ...nums, refereeLog: 'x', ...clearLease }));
  await seed('SC-hyd-aaaaaaab', held);
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaab'), { status: 'refuted', ...nums, imaginaryModes: 2, refereeLog: 'x', ...clearLease }));
});
test('browser: AI screen cannot set ml_stable or ML fields', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(5) });
  const nums = { eHullMeV: 20, imaginaryModes: 0, predictedTcK: 300, lambdaEP: 2.1 };
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'ml_stable', ...nums, refereeLog: 'x', ...clearLease }));
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'checked', ...nums, mlEHullMeV: 0, refereeLog: 'x', ...clearLease }));
});
test('browser: candidates cannot be deleted', async () => {
  await seed('SC-hyd-aaaaaaaa', geminiCand({ createdAt: ago(1) }));
  await assertFails(deleteDoc(cand(db(A), 'SC-hyd-aaaaaaaa')));
});
test('browser: graveyard only for refuted candidates, append-only', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(5), status: 'refuted' });
  await seed('SC-hyd-aaaaaaab', geminiCand({ createdAt: ago(5) }));
  const g = (id, d, over = {}) => setDoc(doc(d, `${BASE}/graveyard/${id}`), { unitId: id, formula: 'Mg2IrH6', stage: 'Unstable', summary: 's', ownerUid: A, createdAt: serverTimestamp(), ...over });
  await assertSucceeds(g('SC-hyd-aaaaaaaa', db(A)));
  await assertFails(g('SC-hyd-aaaaaaab', db(A)));
  await assertFails(updateDoc(doc(db(A), `${BASE}/graveyard/SC-hyd-aaaaaaaa`), { summary: 'changed' }));
});
test('browser: feed posts must point at a real candidate and carry own uid', async () => {
  await seed('SC-hyd-aaaaaaaa', geminiCand({ createdAt: ago(1) }));
  const col = collection(db(A), `${BASE}/feed`);
  await assertSucceeds(addDoc(col, { route: '@alice', unitId: 'SC-hyd-aaaaaaaa', note: 'hi', uid: A, createdAt: serverTimestamp() }));
  await assertFails(addDoc(col, { route: '@alice', unitId: 'SC-hyd-aaaaaaaa', note: 'hi', uid: B, createdAt: serverTimestamp() }));
  await assertFails(addDoc(col, { route: '@alice', unitId: 'SC-hyd-zzzzzzzz', note: 'hi', uid: A, createdAt: serverTimestamp() }));
});
test('browser: contributor awards are small and own-document only; rename allowed', async () => {
  const c = (uid, d) => doc(d, `${BASE}/contributors/${uid}`);
  const award = (pts) => ({ handle: '@alice', points: increment(pts), unitsChecked: increment(1), unitsSubmitted: increment(0), primaryProgram: 'hydrides', lastAwardAt: serverTimestamp() });
  await assertFails(setDoc(c(A, db(A)), award(500), { merge: true }));
  await assertSucceeds(setDoc(c(A, db(A)), award(35), { merge: true }));
  await assertFails(setDoc(c(A, db(B)), award(5), { merge: true }));
  await assertSucceeds(updateDoc(c(A, db(A)), { handle: '@alice2' }));
  await assertFails(setDoc(c(A, db(A)), award(10), { merge: true }));   // within 5 s of the last award
});

// ======================================================================= worker (tc300-worker) writes
test('worker: propose with a structure file (open, or leased to itself)', async () => {
  await assertSucceeds(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand()));
  await assertSucceeds(setDoc(cand(db(A), 'SC-cla-aaaaaaab'), workerCand({
    status: 'in_work', leasedBy: '@worker_al', leaseUid: A, leaseId: 'ls_w', leasedAt: serverTimestamp() })));
});
test('worker: propose denied without a CIF, with a non-CIF, or with guessed numbers', async () => {
  await assertFails(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand({ cifData: '' })));
  await assertFails(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand({ cifData: 'hello world' })));
  await assertFails(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand({ eHullMeV: 10 })));
  await assertFails(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand({ cifData: CIF + 'x'.repeat(2000) })));
  await assertFails(setDoc(cand(db(A), 'SC-cla-aaaaaaaa'), workerCand({ status: 'ml_stable' })));
});
test('worker: can lease an AI-screened (checked) candidate to compute it', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(5), status: 'checked' });
  await assertSucceeds(updateDoc(cand(db(B), 'SC-hyd-aaaaaaaa'), { status: 'in_work', leasedBy: '@bob', leaseUid: B, leaseId: 'ls_b', leasedAt: serverTimestamp() }));
});
test('worker: ml_stable and refuted (Stage 1 final) candidates cannot be leased', async () => {
  for (const status of ['ml_stable', 'refuted']) {
    await seed('SC-cla-aaaaaaaa', { ...workerCand(), createdAt: ago(5), status, mlStage1: stage1({ completedAt: ago(1) }) });
    await assertFails(updateDoc(cand(db(B), 'SC-cla-aaaaaaaa'), { status: 'in_work', leasedBy: '@bob', leaseUid: B, leaseId: 'ls_b', leasedAt: serverTimestamp() }));
  }
});
test('worker: submit ML Stage-1 result (stable)', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit()));
});
test('worker: submit ML Stage-1 result (refuted: above hull / imaginary modes)', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ status: 'refuted', mlEHullMeV: 120.5 })));
  await seed('SC-cla-aaaaaaab', leased(A));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-cla-aaaaaaab'), mlSubmit({ status: 'refuted', mlImaginaryModes: 3 })));
});
test('worker: ML status must match the ML numbers', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ mlImaginaryModes: 2 })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ mlEHullMeV: 51 })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ status: 'refuted' })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ status: 'checked' })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ mlEHullMeV: -5 })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ mlImaginaryModes: 1.5 })));
});
test('worker: ML submit needs the lease (not holder, expired, or not leased)', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertFails(updateDoc(cand(db(B), 'SC-cla-aaaaaaaa'), mlSubmit({}, { workerUid: B })));
  await seed('SC-cla-aaaaaaab', leased(A, { leasedAt: ago(16) }));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaab'), mlSubmit()));
  await seed('SC-cla-aaaaaaac', { ...workerCand(), createdAt: ago(5) });
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaac'), mlSubmit()));
});
test('worker: ML submit may not touch AI-guess fields or other fields', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ eHullMeV: 0 })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ predictedTcK: 300 })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ formula: 'X' })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ leasedBy: '@still' })));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ refereeLog: 'x'.repeat(2001) })));
});
test('worker: provenance must be honest and complete', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  const bad = [
    { label: 'DFT-verified' }, { cifSha256: sha('another structure') }, { workerUid: B },
    { imagTolTHz: 5 }, { nRefPhases: 0 }, { completedAt: ago(1) }, { extraKey: 'x' },
    { packages: 'p'.repeat(301) }, { model: '' }, { runtimeS: 1.5 },
  ];
  for (const b of bad) {
    await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({}, b)));
  }
  const missing = stage1(); delete missing.qMesh;
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ mlStage1: missing })));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit()));
});
test('worker: only one Stage-1 result per candidate', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A, { mlStage1: stage1({ completedAt: ago(30) }), mlEHullMeV: 0, mlImaginaryModes: 0 }));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit()));
});
test('worker: release with a skip note (no usable CIF), tied to the CIF hash', async () => {
  const bad = 'not a cif';
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), cifData: bad, createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(1) });
  const skip = (over = {}) => ({ status: 'conjecture', ...clearLease, mlSkip: { reason: 'no usable CIF', cifSha256: sha(bad), workerUid: A, at: serverTimestamp(), ...over } });
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), skip({ cifSha256: sha('x') })));
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), skip({ workerUid: B })));
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), skip({ reason: '' })));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), skip()));
});
test('worker: give an AI-screened candidate back as AI-screened (only if its AI numbers pass)', async () => {
  await seed('SC-hyd-aaaaaaaa', { ...geminiCand(), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(1) });
  await assertSucceeds(updateDoc(cand(db(A), 'SC-hyd-aaaaaaaa'), { status: 'checked', ...clearLease }));
  await seed('SC-hyd-aaaaaaab', { ...geminiCand({ eHullMeV: 200 }), createdAt: ago(60), status: 'in_work', leaseUid: A, leasedBy: '@a', leaseId: 'ls_a', leasedAt: ago(1) });
  await assertFails(updateDoc(cand(db(A), 'SC-hyd-aaaaaaab'), { status: 'checked', ...clearLease }));
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), { status: 'checked', ...clearLease }));
});
test('worker: graveyard entry after an ML refutation', async () => {
  await seed('SC-cla-aaaaaaaa', leased(A));
  await assertSucceeds(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), mlSubmit({ status: 'refuted', mlEHullMeV: 300 })));
  await assertSucceeds(setDoc(doc(db(A), `${BASE}/graveyard/SC-cla-aaaaaaaa`), {
    unitId: 'SC-cla-aaaaaaaa', formula: 'MgB2', stage: 'Unstable (ML): above hull', summary: 'ML, not DFT', ownerUid: A, createdAt: serverTimestamp() }));
});
test('worker: browser AI screen is refused on an ML-final candidate', async () => {
  await seed('SC-cla-aaaaaaaa', { ...workerCand(), createdAt: ago(5), status: 'ml_stable', mlStage1: stage1({ completedAt: ago(1) }), mlEHullMeV: 0, mlImaginaryModes: 0 });
  await assertFails(updateDoc(cand(db(A), 'SC-cla-aaaaaaaa'), { status: 'refuted', eHullMeV: 0, imaginaryModes: 0, predictedTcK: 0, lambdaEP: 0, refereeLog: 'x', ...clearLease }));
});
test('others: programs and donations stay closed', async () => {
  await assertFails(getDoc(doc(db(A), `${BASE}/programs/x`)));
  await assertFails(setDoc(doc(db(A), `${BASE}/donations/x`), { a: 1 }));
});
test('every denial was decided by the rules logic (no evaluation error, no expression limit)', () => {
  if (badDenials.length) throw new Error(`${badDenials.length} denial(s) not decided cleanly:\n` + badDenials.join('\n'));
});
