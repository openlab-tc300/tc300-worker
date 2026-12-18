# Proposed rules change (NOT applied): Stage 2 re-check, `ml_metastable`, `hullConfidence`

Status: proposal only. The full proposed rules are in `proposed-rules/firestore.rules`. Nothing in
`tc300-site` was edited and the live rules were not touched. Apply only after the user approves.
Tests: `rules-tests/rules.test.mjs` (46 tests with `RULES_PATH=../proposed-rules/firestore.rules`, all pass;
against the live rules the 13 new tests are skipped and the other 33 still pass) and `rules-tests/worker_e2e.py`
(Stage 1 -> Stage 2 with two identities). A local copy of the website that shows the new statuses is in
`../tc300-site-stage2/` (not pushed).

## In plain language

**1. Stage 2: an independent re-check.** Today a candidate that passes the quick ML check (Stage 1) stays
"Stable (ML)" on the word of one volunteer computer. Stage 2 lets a *different* volunteer re-check it with a
*different* ML model (Orb v3 instead of MACE) and slightly different settings. The rules make sure that:
- only a candidate that passed Stage 1 can be leased for Stage 2, and never by the worker who did its Stage 1;
- the Stage-2 worker can give it back only as "Stable (ML)" (with an optional note why it could not run);
- the Stage-2 result is written once, in its own field `mlStage2`; the Stage-1 numbers and the AI guesses
  cannot be changed;
- the new status must match the numbers: **"Verified by two independent ML models (not DFT)"** (`ml_verified`)
  only if the second model also finds E_hull <= 50 meV/atom and no imaginary phonon modes *and* the Stage-1
  numbers could be reproduced; otherwise **"Disputed"** (`disputed`). Both numbers stay visible, with the
  size of the disagreement;
- **anti-cheating:** the Stage-2 worker also re-runs MACE (the Stage-1 model) on the stored structure. The
  rules check that its "reproduced: yes/no" flag is honest: "yes" only if the re-run is within 15 meV/atom of
  the stored Stage-1 E_hull and has the same number of imaginary modes. A Stage-1 worker who typed in good
  numbers for a bad structure is caught here (tested end to end: simple-cubic Mg claimed "stable" becomes
  "Disputed").

What the rules cannot do: they cannot run a model, so a dishonest Stage-2 worker could still lie about its
*own* numbers. The defence is the same as for Stage 1: two different identities must agree, and Stage 3
(DFT) is meant only for `ml_verified` candidates.

**2. `ml_metastable` and `hullConfidence`** (the earlier proposal, merged unchanged): a third Stage-1 label
"Metastable (ML)" for 50 < E_hull <= 150 meV/atom with no imaginary modes, only for the "other" family (no
hydrogen, not boron+carbon together), and a short `hullConfidence` text in the Stage-1 provenance. Effect:
an "other" compound between 50 and 150 can no longer be marked refuted. (Open point for the user, unchanged:
150 is set by diamond; without diamond it would be 110.)

## What changed, rule by rule
| where | change |
|---|---|
| `validStage1()` | allows the optional `hullConfidence` string (<= 200 chars) |
| `mlVerdictMatches()` | adds `ml_metastable` (helpers `hasEl`, `otherFamily`) |
| new helpers | `hasStage1()`, `stage1Passed()`, `stage2Open()`, `validSkip2()`, `validStage2()`, `stage2VerdictMatches()` |
| update branch 1 (lease) | may also lease an `ml_stable` candidate if `stage2Open()`; any candidate with a Stage-1 result can only be leased for Stage 2 and never by its Stage-1 worker (also after an expired Stage-2 lease) |
| branch 3 (release) | only for candidates without a Stage-1 result (a Stage-2 lease cannot be given back as `conjecture`) |
| branch 4 (AI verdict) | refused on candidates with a Stage-1 result (a Stage-2 lease holder cannot overwrite it with AI numbers) |
| new branch 6 | Stage-2 release: back to `ml_stable`, optional `mlStage2Skip` tied to the CIF hash |
| new branch 7 | Stage-2 submit: `mlStage2` (34 keys, all required), status `ml_verified`/`disputed` must match, worker uid must differ from `mlStage1.workerUid`, CIF hash, server time, honest `reproOk` and differences |

The status check runs before the 34-key map check, so a wrong status is refused cheaply: an earlier draft hit
Firestore's limit of 1000 evaluated expressions on such denials (caught by the "every denial was decided by the
rules logic" test).

## `mlStage2` fields
`label` (exactly "ML-computed, approximate — not DFT"), `model`, `modelVersion`, `packages`, `device`,
`workerVersion`, `workerUid`, `workerHandle`, `cifSha256`, `eHullMeV`, `imaginaryModes`, `hullDistMeV`,
`minFreqTHz`, `nRefPhases`, `refSource`, `hullConfidence`, `relaxedSpaceGroup`, `volumeChangePct`, `supercell`,
`qMesh`, `imagTolTHz`, `phononDispA`, `perturbSeed`, `perturbAmpA`, `reproModel`, `reproEHullMeV`,
`reproImaginaryModes` (both null if the MACE re-run was impossible), `reproOk`, `deltaEHullMeV` (Stage 2 minus
Stage 1), `deltaImaginaryModes`, `disputeReason`, `runtimeS`, `tc` ("not computed in Stage 2"), `completedAt`.
About 1.3 KB. Also new: `mlStage2Skip` (`reason`, `cifSha256`, `workerUid`, `at`).

## Site changes (done only in the local copy `../tc300-site-stage2/`)
`app.js`: status labels (`ml_metastable`, `ml_verified` "Verified by two independent ML models (not DFT)",
`disputed` "Disputed"), colours, programme counters, a counter on the front page, a Stage 2 block in the
candidate drawer (numbers, difference to Stage 1, MACE re-run, reason, provenance), lease texts, and an expired
Stage-2 lease shown as `ml_stable` (not `conjecture`). `index.html`: tag colours, status filter options, the
Stage 2 block, the counter. `firestore.rules` in that copy = the proposed rules.

## Exact diff for `tc300-site/firestore.rules`

```diff
@@ -1,7 +1,8 @@
 rules_version = '2';
 // OpenLab · Tc = 300 K: Firestore security rules.
-// Every write the website (app.js) and the volunteer worker (tc300-worker, Stage 1 ML screen)
-// performs is listed here; anything else is refused. Tests: tc300-worker/rules-tests.
+// Every write the website (app.js) and the volunteer worker (tc300-worker: Stage 1 ML screen and
+// Stage 2 independent ML re-check) performs is listed here; anything else is refused.
+// Tests: tc300-worker/rules-tests. PROPOSED VERSION (Stage 2 + ml_metastable + hullConfidence), not live.
 // Paste into Firebase console -> Firestore Database -> Rules, then Publish.
 service cloud.firestore {
   match /databases/{database}/documents {
@@ -82,7 +83,7 @@
           && m.keys().hasOnly(['label', 'model', 'modelVersion', 'packages', 'device', 'workerVersion',
                'workerUid', 'workerHandle', 'cifSha256', 'relaxedFormula', 'relaxedSpaceGroup',
                'volumeChangePct', 'fmaxEvA', 'hullDistMeV', 'nRefPhases', 'refSource', 'supercell',
-               'qMesh', 'imagTolTHz', 'minFreqTHz', 'runtimeS', 'tc', 'completedAt'])
+               'qMesh', 'imagTolTHz', 'minFreqTHz', 'runtimeS', 'tc', 'completedAt', 'hullConfidence'])
           && m.keys().hasAll(['label', 'model', 'modelVersion', 'packages', 'device', 'workerUid',
                'cifSha256', 'nRefPhases', 'supercell', 'qMesh', 'imagTolTHz', 'runtimeS', 'completedAt'])
           && m.label == 'ML-computed, approximate — not DFT'
@@ -91,6 +92,7 @@
           && validStr(m.get('workerVersion', ''), 20) && validStr(m.get('workerHandle', ''), 32)
           && validStr(m.get('relaxedFormula', ''), 60) && validStr(m.get('relaxedSpaceGroup', ''), 24)
           && validStr(m.get('refSource', ''), 120) && validStr(m.get('tc', ''), 40)
+          && validStr(m.get('hullConfidence', ''), 200)
           && m.get('volumeChangePct', 0) is number && m.get('fmaxEvA', 0) is number
           && m.get('hullDistMeV', 0) is number && m.get('minFreqTHz', 0) is number
           && m.workerUid == uid()
@@ -102,9 +104,89 @@
           && m.completedAt == request.time;
       }
       // ML status must match the ML numbers. Tc is not part of Stage 1.
+      // 'ml_metastable' (calibrated 2026-12-12 on 17 synthesized controls): 50 < E_hull <= 150 meV/atom,
+      // no imaginary modes, and only for the 'other' family: no hydrogen, and not boron+carbon together.
+      function hasEl(sym) {   // capital letter = start of a symbol; not followed by a lower-case letter ('B' is not 'Ba')
+        return d().formula.matches('.*' + sym + '([^a-z].*)?');
+      }
+      function otherFamily() {
+        return !hasEl('H') && !(hasEl('B') && hasEl('C'));
+      }
       function mlVerdictMatches() {
         return (d().status == 'ml_stable' && d().mlEHullMeV <= 50 && d().mlImaginaryModes == 0)
-          || (d().status == 'refuted' && (d().mlEHullMeV > 50 || d().mlImaginaryModes > 0));
+          || (d().status == 'ml_metastable' && d().mlEHullMeV > 50 && d().mlEHullMeV <= 150
+              && d().mlImaginaryModes == 0 && otherFamily())
+          || (d().status == 'refuted' && (d().mlImaginaryModes > 0 || d().mlEHullMeV > 150
+              || (d().mlEHullMeV > 50 && !otherFamily())));
+      }
+
+      // ---------- Stage 2: independent re-check of a Stage-1 pass by a DIFFERENT worker ----------
+      function hasStage1() { return old().get('mlStage1', null) != null; }
+      function stage1Passed() {
+        return old().get('mlEHullMeV', 100000) <= 50 && old().get('mlImaginaryModes', 1) == 0;
+      }
+      // Open for Stage 2: Stage 1 passed, no Stage-2 result yet, and the caller did not do Stage 1.
+      function stage2Open() {
+        return hasStage1() && !('mlStage2' in old()) && stage1Passed()
+          && old().mlStage1.get('workerUid', '') != uid();
+      }
+      function validSkip2() {
+        let m = request.resource.data.mlStage2Skip;
+        return m is map
+          && m.keys().hasOnly(['reason', 'cifSha256', 'workerUid', 'at'])
+          && m.keys().hasAll(['reason', 'cifSha256', 'workerUid', 'at'])
+          && nonEmptyStr(m.reason, 200)
+          && m.workerUid == uid()
+          && m.at == request.time
+          && m.cifSha256 == sha256Hex(old().cifData);
+      }
+      // Stage-2 record. Its own numbers (second ML model) plus the MACE re-run of Stage 1 (anti-cheating):
+      // reproOk must say truthfully whether the re-run lands within 15 meV/atom and on the same number of
+      // imaginary modes as the stored Stage-1 numbers; the differences must be the real differences.
+      function validStage2() {
+        let m = request.resource.data.mlStage2;
+        let e1 = old().mlEHullMeV;
+        // every key is required (34), so no key can be missing or extra, and each is read directly
+        return m is map && m.size() == 34
+          && m.keys().hasAll(['label', 'model', 'modelVersion', 'packages', 'device', 'workerVersion',
+               'workerUid', 'workerHandle', 'cifSha256', 'eHullMeV', 'imaginaryModes', 'hullDistMeV',
+               'minFreqTHz', 'nRefPhases', 'refSource', 'hullConfidence', 'relaxedSpaceGroup',
+               'volumeChangePct', 'supercell', 'qMesh', 'imagTolTHz', 'phononDispA', 'perturbSeed',
+               'perturbAmpA', 'reproModel', 'reproEHullMeV', 'reproImaginaryModes', 'reproOk',
+               'deltaEHullMeV', 'deltaImaginaryModes', 'disputeReason', 'runtimeS', 'tc', 'completedAt'])
+          && m.label == 'ML-computed, approximate — not DFT'
+          && m.completedAt == request.time
+          && m.workerUid == uid() && m.workerUid != old().mlStage1.get('workerUid', '')
+          && m.cifSha256 == sha256Hex(old().cifData)
+          && nonEmptyStr(m.model, 80) && validStr(m.modelVersion, 80)
+          && validStr(m.packages, 300) && validStr(m.device, 60)
+          && validStr(m.workerVersion, 20) && validStr(m.workerHandle, 32)
+          && validStr(m.refSource, 120) && validStr(m.hullConfidence, 200)
+          && validStr(m.relaxedSpaceGroup, 24) && validStr(m.disputeReason, 200) && validStr(m.tc, 40)
+          && m.hullDistMeV is number && m.minFreqTHz is number && m.volumeChangePct is number
+          && m.phononDispA is number && m.perturbAmpA is number && m.perturbSeed is int
+          && intIn(m.nRefPhases, 1, 200) && intIn(m.runtimeS, 0, 1000000)
+          && nonEmptyStr(m.supercell, 40) && nonEmptyStr(m.qMesh, 40)
+          && numIn(m.imagTolTHz, 0, 1)
+          && nonEmptyStr(m.reproModel, 80)
+          && math.abs(m.deltaEHullMeV - (m.eHullMeV - e1)) <= 0.051
+          && m.deltaImaginaryModes == m.imaginaryModes - old().mlImaginaryModes
+          && ((m.reproEHullMeV == null && m.reproImaginaryModes == null && m.reproOk == false)
+              || (numIn(m.reproEHullMeV, 0, 10000) && intIn(m.reproImaginaryModes, 0, 1000)
+                  && m.reproOk == (math.abs(m.reproEHullMeV - e1) <= 15
+                                   && m.reproImaginaryModes == old().mlImaginaryModes)));
+      }
+      // Stage-2 status must match: verified only if the second model passes the SAME thresholds as Stage 1
+      // and the Stage-1 numbers were reproduced; anything else is 'disputed'. Stage-1 fields stay as they are.
+      // (Checked before validStage2(), and type-checked here, so a mismatch is refused cheaply.)
+      function stage2VerdictMatches() {
+        let m = request.resource.data.mlStage2;
+        let pass2 = m.get('eHullMeV', 100000) is number && m.get('imaginaryModes', 1) is int
+          && m.get('eHullMeV', 100000) <= 50 && m.get('imaginaryModes', 1) == 0;
+        let ok = m.get('reproOk', false) == true;
+        return (d().status == 'ml_verified' && pass2 && ok)
+          || (d().status == 'disputed' && (!pass2 || !ok) && m.get('reproOk', null) is bool
+              && numIn(m.get('eHullMeV', -1), 0, 10000) && intIn(m.get('imaginaryModes', -1), 0, 1000));
       }
 
       // Create: a Gemini agent (AI-guessed numbers) or a worker (structure file, no guessed numbers)
@@ -154,7 +236,10 @@
             d().status == 'in_work' && ch.hasAny(['leaseId'])
             && ch.hasOnly(['status', 'leasedBy', 'leaseUid', 'leaseId', 'leasedAt'])
             && (old().status == 'conjecture' || old().status == 'checked'
-                || (old().status == 'in_work' && leaseExpired()))
+                || (old().status == 'in_work' && leaseExpired())
+                || (old().status == 'ml_stable' && stage2Open()))
+            // a candidate with a Stage-1 result can only be leased for Stage 2, never by its Stage-1 worker
+            && (!hasStage1() || stage2Open())
             && d().leaseUid == uid() && validHandle(d().leasedBy)
             && nonEmptyStr(d().leaseId, 40) && d().leasedAt == request.time
           )
@@ -165,7 +250,7 @@
           // 3. Release: the lease holder gives it back as an open conjecture (or, if its AI numbers
           //    pass, as AI-screened again). A worker may add mlSkip saying why it could not run.
           || (
-            held && (d().status == 'conjecture' || d().status == 'checked')
+            held && (d().status == 'conjecture' || d().status == 'checked') && !hasStage1()
             && ch.hasOnly(['status', 'leasedBy', 'leaseUid', 'leaseId', 'leasedAt', 'mlSkip'])
             && leaseCleared()
             && (d().status == 'conjecture' || aiNumbersPass())
@@ -174,6 +259,7 @@
           // 4. Submit an AI screening verdict: only the lease holder; the verdict must fit the numbers.
           || (
             held && (d().status == 'checked' || d().status == 'refuted') && !ch.hasAny(['mlStage1'])
+            && !hasStage1()
             && ch.hasOnly(['status', 'leasedBy', 'leaseUid', 'leaseId', 'leasedAt',
                  'eHullMeV', 'imaginaryModes', 'predictedTcK', 'lambdaEP', 'refereeLog'])
             && leaseCleared() && validNumbers() && verdictMatchesNumbers()
@@ -190,6 +276,25 @@
             && mlVerdictMatches()
             && validStr(d().refereeLog, 2000)
             && validStage1()
+          )
+          // 6. Stage-2 release: the Stage-2 lease holder gives a Stage-1 pass back as 'ml_stable'
+          //    (optionally with mlStage2Skip saying why the second model could not run).
+          || (
+            held && hasStage1() && d().status == 'ml_stable' && stage1Passed()
+            && ch.hasOnly(['status', 'leasedBy', 'leaseUid', 'leaseId', 'leasedAt', 'mlStage2Skip'])
+            && leaseCleared()
+            && (!ch.hasAny(['mlStage2Skip']) || validSkip2())
+          )
+          // 7. Submit a Stage-2 result: only the Stage-2 lease holder (never the Stage-1 worker), only once,
+          //    only mlStage2 + status + lease fields + refereeLog. Stage-1 and AI fields cannot be touched.
+          || (
+            held && ch.hasAny(['mlStage2']) && hasStage1() && !('mlStage2' in old()) && stage1Passed()
+            && ch.hasOnly(['status', 'leasedBy', 'leaseUid', 'leaseId', 'leasedAt', 'mlStage2', 'refereeLog'])
+            && leaseCleared()
+            && validStr(d().refereeLog, 2000)
+            && request.resource.data.mlStage2 is map
+            && stage2VerdictMatches()
+            && validStage2()
           );
       }
       allow update: if signedIn() && updateOk();
```

## Update 2026-12-12 (review fixes): calibrated probabilities, `ml_uncertain`, soft modes

Still a proposal; nothing live was touched. Same changes in `../tc300-api/firestore.rules` (combined rules).

**In plain language.** The worker no longer has to say a flat "yes/no" at 50 meV/atom. It now reports how
likely it is that a proper DFT calculation would put the compound within 50 meV/atom of the hull
(`mlPStable`, 0 to 1) and within the metastable band of its family (`mlPMetastable`: 150 for most
compounds, no band for hydrides and B-C frameworks). The status follows those two numbers:
`ml_stable` (P >= 0.5), `ml_metastable` (band P >= 0.5), **`ml_uncertain`** (new: the better of the two is
between 0.2 and 0.5, i.e. "not refuted, needs a DFT look") or `refuted`. A worker sends these fields only
with `--rules-v2`; without it the worker writes exactly what the live rules accept today.

| where | change |
|---|---|
| `validStage1()` | optional `pStable`, `pMetastable` (numbers), `calibration` (<= 60 chars), `softMode` (<= 120 chars), `eHullZpeMeV`, `eHull300KMeV` (numbers, report only) |
| new `mlVerdictMatchesV3()` | used when the submit carries `mlPStable`/`mlPMetastable`: both in [0, 1], `mlPMetastable >= mlPStable`; `ml_stable` needs P >= 0.5, 0 imaginary modes and ML E_hull <= 150 (cap); `ml_metastable` band P >= 0.5, E_hull <= 300, never for B+C; `ml_uncertain` 0.2 <= band P < 0.5, E_hull <= 300; `refuted` imaginary modes or band P < 0.2 |
| branch 5 (Stage-1 submit) | may also write `mlPStable`, `mlPMetastable`; old-style submits (without them) keep the old check |
| `stage1Passed()` | with `mlPStable`: P >= 0.5 (and 0 imaginary modes); without: E_hull <= 50 as before |
| `validStage2()` | 37 keys (new: `pStable`, `calibration`, `softMode`); `hasAll()` replaced by "size 37 + every key read directly" and the nine free-text caps by one shared budget (876 characters), to stay inside Firestore's 1000-expression limit |
| `stage2VerdictMatches()` | `ml_verified` needs the second model's own `pStable` >= 0.5, 0 imaginary modes and E_hull <= 150 |

What the rules cannot check: the error model itself (no erf in the rules language). A worker could write a
too-optimistic P for its E_hull, within the caps above. Stage 2 re-runs the Stage-1 model and recomputes P,
so a dishonest P is caught there (same defence as for the numbers themselves).
Tests: `rules-tests/rules.test.mjs` 49 (3 new calibrated tests, Stage-2 tests updated), all pass against
`proposed-rules/firestore.rules` and against `../tc300-api/firestore.rules`.
Website: the `ml_uncertain` label and colour are in `tc300-site-v3` (local commits, not deployed).
