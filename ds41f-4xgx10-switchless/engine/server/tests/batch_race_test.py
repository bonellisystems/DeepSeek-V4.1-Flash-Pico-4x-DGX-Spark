#!/usr/bin/env python3
"""Regression test for a batched-start bug: a resume of session X (a request on X's own session id whose
prompt diverges inside X's history, so the server drops X's state past that point) and a fork of X (a new
session id whose base is X and whose prompt shares a prefix with X) submitted in the same burst, so the
server's batched start (try_batch_start) plans both before running either's state operations. Before the
guard, the resume's drop released X's end snapshot before the fork restored it and rank 0 aborted with
"state: session N has no end snapshot". The fixed server must finish every request. Needs a server with
batched starts on (the service defaults: DSGB10_BATCH_PREFILL set, DSGB10_BATCH_PREFILL_WARM not 0) and
--slots of at least bases * (forks + 1).

  python3 engine/server/tests/batch_race_test.py --socket S
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slice_test import Mux  # noqa: E402
from serve_test import load_npy_i32  # noqa: E402

S0 = 0x7261636500000000  # 'race'

fails = 0


def check(cond, what):
    global fails
    print('  %s: %s' % ('ok' if cond else 'FAIL', what))
    sys.stdout.flush()
    fails += not cond


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    ap.add_argument('--bases', type=int, default=4)
    ap.add_argument('--forks', type=int, default=2)
    ap.add_argument('--rounds', type=int, default=5)
    a = ap.parse_args()

    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)
    used = set()
    hist = {}
    prompt0 = {}

    print('1. seed %d sessions' % a.bases)
    seed_rids = {}
    for k in range(a.bases):
        s = S0 + 1 + k
        used.add(s)
        prompt = T[k * 5000:k * 5000 + 300]
        rid = e.start('seed%d' % k, s, prompt, max_new=16)
        seed_rids[k] = (rid, prompt)
    e.pump(lambda: e.finished(*[r for r, _ in seed_rids.values()]), timeout=300)
    for k in range(a.bases):
        rid, prompt = seed_rids[k]
        rec = e.recs[rid]
        check(rec['done']['reason'] != 'error', 'seed %d finished (%s)' % (k, rec['done']['reason']))
        prompt0[k] = prompt
        hist[k] = prompt + rec['ids']

    fork_ctr = 0
    for r in range(a.rounds):
        print('2. round %d: %d resumes + %d forks' % (r, a.bases, a.bases * a.forks))
        reqs = []
        for k in range(a.bases):
            s = S0 + 1 + k
            # tails of 140 new positions (at least kReplay, 128): every restart plan is usable whatever the
            # decoder rings hold, so the resume restarts at 300 and the forks restore the end snapshot
            o = 200000 + 1000 * r + 200 * k
            p = prompt0[k] + T[o:o + 140]
            reqs.append(('resume%d' % k, s, p, 0))
        for k in range(a.bases):
            for j in range(a.forks):
                s = S0 + 1000 + fork_ctr
                fork_ctr += 1
                used.add(s)
                o = 230000 + 5000 * r + 1000 * k + 200 * j
                p = hist[k][:250] + T[o:o + 140]
                reqs.append(('fork%d_%d' % (k, j), s, p, S0 + 1 + k))
        rids = []
        for name, s, p, base in reqs:
            rids.append(e.start(name, s, p, max_new=8, base=base))
        try:
            e.pump(lambda: e.finished(*rids), timeout=300)
        except (EOFError, ConnectionError, OSError) as ex:
            check(False, 'round %d: engine closed the socket (%s); rank 0 probably aborted '
                         '(look for "no end snapshot" in its log)' % (r, ex))
            print('batch_race_test: %d failed' % fails)
            return 1
        except TimeoutError:
            check(False, 'round %d: pump timed out; rank 0 probably aborted '
                         '(look for "no end snapshot" in its log)' % r)
            print('batch_race_test: %d failed' % fails)
            return 1
        bad = []
        n_res_ok = n_fork_ok = 0
        for (name, s, p, base), rid in zip(reqs, rids):
            rec = e.recs[rid]
            ok = rec['done']['reason'] != 'error' and rec['done']['completion'] >= 1
            if ok:
                if name.startswith('resume'):
                    n_res_ok += 1
                else:
                    n_fork_ok += 1
            else:
                bad.append('%s: reason %s, error %r' % (name, rec['done']['reason'], rec['done']['error']))
        check(not bad, 'round %d: resumes ok %d/%d, forks ok %d/%d%s' % (
            r, n_res_ok, a.bases, n_fork_ok, a.bases * a.forks,
            '' if not bad else '; failing: ' + ', '.join(bad)))
        for k in range(a.bases):
            rid = rids[k]
            rec = e.recs[rid]
            hist[k] = reqs[k][2] + rec['ids']

    print('3. the engine still serves after the bursts')
    s = S0 + 999
    used.add(s)
    rid = e.start('after', s, T[:64], max_new=4)
    e.pump(lambda: e.finished(rid), timeout=300)
    check(e.recs[rid]['done']['reason'] != 'error',
          'a plain request after the bursts finished (%s)' % e.recs[rid]['done']['reason'])

    for s in sorted(used):
        e.release(s)
    print('batch_race_test: %d failed' % fails)
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
