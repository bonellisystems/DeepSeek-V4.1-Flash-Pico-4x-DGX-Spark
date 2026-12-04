#!/usr/bin/env python3
"""The prefill interleave (docs/batching.md, "B2: the prefill interleave") through rank 0's socket: decoding
requests and a multi-chunk prompt that arrives while they decode must each give what they give alone, bit for bit
(tokens and log-probabilities), with the flag off or on; with it on, rank 0's log must show the gaps.

  # server: --mode serve --slots 4 (serve's defaults otherwise; CED chunks of 8192), and for the flag
  # --setenv DSGB10_PREFILL_INTERLEAVE=1 [--setenv DSGB10_PREFILL_INTERLEAVE_ROWS=4096]
  python3 engine/server/tests/interleave_test.py --socket S --tokens T --prefill-rows 8192 \\
      --rank0-log LOG --expect-interleave            # or --expect-no-interleave with the flag off

Passing configurations tested: --no-spec, or drafts with DSGB10_NORM_EXACT=1 DSGB10_R16_EXACT=63 (with drafts
at the defaults, batched steps of 9-16 rows round differently from a request's steps alone, flag or no flag).
--prefill-rows is the server's; the env row cap is varied separately. Allow at least --streams + 1 slots.

Mux timestamps arrivals by frame. In-flight decode frames from before
admission can fall inside the client window, so assertions about gap
execution use the rank-0 log.
Baseline cancellation timing is estimated from isolated prefill time.
"""
import argparse
import itertools
import json
import random
import re
import time
from pathlib import Path

from interleave_bench import gap_summary, overlapping_gaps
from slice_test import Mux, load_npy_i32


GAP_LINE = re.compile(
    rb'^serve: req (\d+) gap at (\d+) of (\d+): (\d+) requests, '
    rb'(\d+) steps seen, (\d+) tokens in \d+(?:\.\d+)? ms\r?$'
)


def compare(actual, expected, cancelled=False):
    for key in ('ids', 'lp'):
        reference = expected[key][:len(actual['ids'])] if cancelled else expected[key]
        assert actual[key] == reference, (actual['name'], key, len(actual[key]), len(reference))
    assert len(actual['lp']) == len(actual['ids']), actual['name']
    reason = 'cancelled' if cancelled else expected['done']['reason']
    assert actual['done']['reason'] == reason, (actual['name'], actual['done'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    parser.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    parser.add_argument('--streams', type=int, default=3)
    parser.add_argument('--prefill-rows', type=int, default=4096)
    parser.add_argument('--decode-tokens', type=int, default=256)
    parser.add_argument('--rank0-log', type=Path, help='line-buffered rank-0 engine log')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--expect-interleave', action='store_true')
    mode.add_argument('--expect-no-interleave', action='store_true')
    args = parser.parse_args()
    if args.streams < 1 or args.prefill_rows < 128 or args.decode_tokens < 64:
        parser.error('need at least one stream, 128 rows and 64 decode tokens')
    if (args.expect_interleave or args.expect_no_interleave) and args.rank0_log is None:
        parser.error('expectation modes require --rank0-log')
    if args.rank0_log is not None and not args.rank0_log.is_file():
        parser.error('--rank0-log must point to an existing file')
    log_start = args.rank0_log.stat().st_size if args.rank0_log else 0
    tokens = load_npy_i32(args.tokens)
    e = Mux(args.socket)
    e.s.settimeout(120)
    rng = random.SystemRandom()
    sessions = itertools.count(rng.getrandbits(63))
    e.next_id = rng.getrandbits(63)

    def start(name, prompt, **options):
        return e.start(name, next(sessions), prompt, n_top=0, keep=False, **options)

    def alone(name, prompt, **options):
        rid = start(name, prompt, **options)
        e.pump(lambda: e.finished(rid))
        rec = e.recs[rid]
        assert rec['done']['reason'] == 'length', (name, rec['done'])
        assert len(rec['ids']) == len(rec['lp']) == options['max_new'], name
        return rec

    peers = []
    for i in range(args.streams):
        prompt = tokens[i * 1000:(i + 1) * 1000]
        assert len(prompt) == 1000
        options = dict(max_new=args.decode_tokens, temp=0.7 if i % 2 else 0, seed=100 + i)
        peers.append((prompt, options, alone(f'decoder-{i}', prompt, **options)))

    for case in ('exact', 'cancel-prefill', 'cancel-decoder', 'length', 'short-tail'):
        chunks = 10 if case == 'length' else 3
        size = chunks * args.prefill_rows + (6 if case == 'short-tail' else 0)
        prompt = tokens[-size:]
        assert len(prompt) == size and size + 16 <= e.max_ctx
        arrival_options = dict(max_new=16, temp=0.7, seed=77)
        arrival_ref = alone(case, prompt, **arrival_options)
        active = peers.copy()
        if case == 'length':
            p, opt, _ = active[0]
            opt = dict(opt, max_new=32)
            active[0] = (p, opt, alone('short-decoder', p, **opt))
        decoders = [start(f'{case}-{i}', p, **opt) for i, (p, opt, _) in enumerate(active)]
        e.pump(lambda: all(e.ntok(r) >= 1 for r in decoders))
        if case == 'length':
            e.pump(lambda: e.ntok(decoders[0]) >= 24)
        assert not any(e.finished(r) for r in decoders), (case, 'decoder ended before submit')
        before = {r: e.ntok(r) for r in decoders}
        arrival = start(case, prompt, **arrival_options)
        cancelled = None
        if case.startswith('cancel-'):
            cancelled = arrival if case == 'cancel-prefill' else decoders[0]
            if args.expect_interleave:
                e.pump(lambda: e.ntok(decoders[0]) > before[decoders[0]] or
                       e.ntok(arrival) or e.finished(arrival))
                assert not e.ntok(arrival) and not e.finished(arrival), case
            else:
                time.sleep(max(0.001, arrival_ref['done']['prefill_us'] / 4e6))
            e.cancel(cancelled)

        e.pump(lambda: e.finished(arrival, *decoders))
        new = e.recs[arrival]
        compare(new, arrival_ref, cancelled == arrival)
        if cancelled == arrival:
            assert not new['t_tok'], case
        elif cancelled is not None and args.expect_interleave:
            assert e.recs[cancelled]['done']['t'] <= new['t_tok'][0], case
        begin = new['t_submit']
        end = new['t_tok'][0] if new['t_tok'] else new['done']['t']
        gaps = []
        if args.rank0_log:
            with args.rank0_log.open('rb') as log:
                log.seek(log_start)
                for line in log:
                    match = GAP_LINE.fullmatch(line.rstrip(b'\n'))
                    if match:
                        rid, pos, total, requests, steps, emitted = map(int, match.groups())
                        if rid == arrival:
                            assert 0 < pos < total == size and requests > 0, line
                            gaps.append(dict(pos=pos, requests=requests, steps=steps, tokens=emitted))
        if args.expect_interleave and case in ('exact', 'short-tail'):
            assert any(g['tokens'] > 0 for g in gaps), (case, 'no gap emitted tokens', gaps)
        if args.expect_no_interleave:
            assert not gaps, (case, gaps)
        print(json.dumps({'case': case, 'ttft_s': end - begin if new['t_tok'] else None,
                          'engine_gaps': gaps}))
        for i, (rid, (_, _, ref)) in enumerate(zip(decoders, active)):
            rec = e.recs[rid]
            compare(rec, ref, cancelled == rid)
            count = sum(begin < t < end for t in rec['t_tok'])
            if case == 'length' and i == 0 and args.expect_interleave:
                assert begin < rec['done']['t'] < end, (case, rec['done'])
            print(json.dumps({'stream': i, 'tokens_in_window': count,
                              'gaps_s': gap_summary(overlapping_gaps(rec['t_tok'], [(begin, end)]))}))
    e.s.close()


if __name__ == '__main__':
    main()

