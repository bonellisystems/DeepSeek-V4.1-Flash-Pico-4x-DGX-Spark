#!/usr/bin/env python3
"""Measure a development dsfront through its OpenAI-compatible /v1 endpoint.

Set OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL or use --base-url,
--api-key and --model. Prompt sizes are targets using spaced random digits.
The JSON includes actual prompt counts from usage (including chat framing).
Gaps use per-token logprob records and client receipt times. Tokens from
one event share a timestamp. Prefill windows are submit-to-first-token
intervals and include admission, network time and frontend work.
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

CODE_TEXT = ''


def gap_summary(values):
    values = sorted(values)
    result = {'count': len(values), 'max': values[-1] if values else None}
    for quantile in (50, 95, 99):
        result[f'p{quantile}'] = values[math.ceil(quantile * len(values) / 100) - 1] if values else None
    return result


def overlapping_gaps(times, windows):
    windows = sorted(windows)
    gaps = []
    index = 0
    for start, end in zip(times, times[1:]):
        while index < len(windows) and windows[index][1] <= start:
            index += 1
        if index < len(windows) and windows[index][0] < end:
            gaps.append(end - start)
    return gaps


def prompt_for(size, seed):
    rng = random.Random(seed)
    digits = ' '.join(str(rng.randrange(10)) for _ in range(max(1, (size - 32) // 2)))
    return f'Run {seed}. Continue writing an endless numbered list of distinct short facts.\nData: {digits}'


def request(args, url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {'Content-Type': 'application/json'}
    if args.api_key:
        headers['Authorization'] = f'Bearer {args.api_key}'
    return urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=args.timeout_s)


def stream(args, size, seed, length, deadline, content=None):
    payload = dict(model=args.model, temperature=args.temperature, max_tokens=length,
                   messages=[{'role': 'user', 'content': content or prompt_for(size, seed)}],
                   stream=True, stream_options={'include_usage': True})
    # --agent-like: no seed and no logprobs, as opencode sends (a seed changes the engine's sampling path; logprobs keep
    # the full head); token times then come from content deltas (one per delta), tok/s from /metrics
    if not args.agent_like:
        payload.update(seed=seed, logprobs=True)
    record = dict(target_prompt_tokens=size, times=[], first=None, usage=None, error=None)
    record['submit'] = time.monotonic()
    try:
        with request(args, args.base_url.rstrip('/') + '/chat/completions', payload) as response:
            for line in response:
                now = time.monotonic()
                if now >= deadline:
                    break
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if event.get('error'):
                    record['error'] = 'SSE error'
                    break
                if event.get('usage'):
                    record['usage'] = event['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta') or {}
                    count = len((choice.get('logprobs') or {}).get('content') or [])
                    if args.agent_like and (delta.get('content') or delta.get('reasoning_content')):
                        count = 1
                    if (count or delta.get('content') or delta.get('reasoning_content')) and record['first'] is None:
                        record['first'] = now
                    record['times'].extend([now] * count)
    except urllib.error.HTTPError as error:
        record['error'] = f'HTTP {error.code}'
        error.close()
    except (OSError, ValueError, urllib.error.URLError) as error:
        record['error'] = type(error).__name__
    record['end'] = time.monotonic()
    return record


def metrics(args, origin, deadline, samples):
    names = ('tensorfold:generation_tokens_total', 'tensorfold:generation_tokens_running')
    pattern = re.compile(r'^(' + '|'.join(names) + r')(?:\{[^}]*\})?\s+(\S+)')
    previous = None
    tick = origin
    while tick <= deadline:
        time.sleep(max(0, tick - time.monotonic()))
        if time.monotonic() > deadline + 0.1:
            break
        try:
            with request(args, args.metrics_url) as response:
                values = {}
                for line in response:
                    match = pattern.match(line.decode())
                    if match:
                        name, raw = match.groups()
                        values[name] = values.get(name, 0) + float(raw)
            if set(values) == set(names) and all(math.isfinite(v) for v in values.values()):
                now = time.monotonic()
                total = sum(values.values())
                rate = None
                if previous and total >= previous[1] and values[names[0]] >= previous[2]:
                    rate = (total - previous[1]) / (now - previous[0])
                samples.append({'elapsed_s': now - origin, 'tok_s': rate, **values})
                previous = now, total, values[names[0]]
        except (OSError, ValueError, urllib.error.URLError):
            previous = None
        tick = origin + math.floor(time.monotonic() - origin) + 1


def code_prompt(args, index):
    # --stream-text: a slice of about --stream-chars characters of a code/text file per stream (a different offset each),
    # with a coding instruction, so the decoding streams look like agent turns: long context, code output
    text = CODE_TEXT
    start = (index * 7919 * 13) % max(1, len(text) - args.stream_chars)
    return ('Rewrite the following source code in full, keeping its behaviour, with a docstring and a comment on every '
            'function, then list three possible bugs.\n\n' + text[start:start + args.stream_chars])


def background(args, index, deadline):
    records = []
    while time.monotonic() < deadline:
        seed = 10_000 + 10_000 * index + len(records)
        rec = stream(args, 128, seed, args.decode_tokens, deadline,
                     content=code_prompt(args, index + len(records)) if args.stream_text else None)
        records.append(rec)
        if rec['error'] or not rec['times']:
            break
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default=os.getenv('OPENAI_BASE_URL', 'http://127.0.0.1:8080/v1'))
    parser.add_argument('--api-key', default=os.getenv('OPENAI_API_KEY'))
    parser.add_argument('--model', default=os.getenv('OPENAI_MODEL'))
    parser.add_argument('--metrics-url', default=os.getenv('PICO_METRICS_URL'))
    parser.add_argument('--streams', type=int, default=8)
    parser.add_argument('--prompt-sizes', type=int, nargs='+', default=[1024, 8192, 32768])
    parser.add_argument('--period-s', type=float, default=10)
    parser.add_argument('--duration-s', type=float, default=60)
    parser.add_argument('--decode-tokens', type=int, default=4096)
    parser.add_argument('--timeout-s', type=float, default=20)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--stream-text', help="file whose slices are the decoding streams' prompts (code-like load)")
    parser.add_argument('--stream-chars', type=int, default=60000, help='characters of --stream-text per stream')
    parser.add_argument('--no-arrivals', action='store_true', help='decoding streams only (decode-efficiency screens)')
    parser.add_argument('--agent-like', action='store_true', help='no seed and no logprobs in requests, as agents send')
    args = parser.parse_args()
    global CODE_TEXT
    CODE_TEXT = open(args.stream_text, encoding='utf-8', errors='ignore').read() if args.stream_text else ''
    if not args.model or min(args.streams, args.period_s, args.duration_s, args.decode_tokens,
                             args.timeout_s, *args.prompt_sizes) <= 0:
        parser.error('specify a model and positive workload parameters')
    if not args.metrics_url:
        args.metrics_url = args.base_url.rstrip('/').removesuffix('/v1') + '/metrics'

    origin = time.monotonic()
    deadline = origin + args.duration_s
    samples = []
    sampler = threading.Thread(target=metrics, args=(args, origin, deadline, samples))
    sampler.start()
    arrivals = []
    count = 0 if args.no_arrivals else math.ceil(args.duration_s / args.period_s) - 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.streams + max(1, count)) as pool:
        peers = [pool.submit(background, args, index, deadline) for index in range(args.streams)]
        for index in range(count):
            target = origin + args.period_s * (index + 1)
            time.sleep(max(0, target - time.monotonic()))
            if time.monotonic() >= deadline:
                break
            size = args.prompt_sizes[index % len(args.prompt_sizes)]
            arrivals.append(pool.submit(stream, args, size, 1000 + index, 8, deadline))
        added = [future.result() for future in arrivals]
        decoders = [future.result() for future in peers]
    sampler.join()

    windows = [(r['submit'], r['first'] or min(r['end'], deadline)) for r in added]
    output = dict(wall_s=time.monotonic() - origin, duration_s=args.duration_s, metrics_1s=samples,
                  ttft_s=gap_summary([r['first'] - r['submit'] for r in added if r['first']]),
                  arrivals=[], streams=[])
    output['aggregate_tok_s'] = gap_summary([s['tok_s'] for s in samples if s['tok_s'] is not None])
    output['stream_prompt_tokens'] = sorted(r['usage']['prompt_tokens'] for records in decoders for r in records if r['usage'])
    for r in added:
        output['arrivals'].append(dict(target_prompt_tokens=r['target_prompt_tokens'], usage=r['usage'],
                                       ttft_s=r['first'] - r['submit'] if r['first'] else None, error=r['error']))
    for index, records in enumerate(decoders):
        gaps = [b - a for r in records for a, b in zip(r['times'], r['times'][1:])]
        during = [gap for r in records for gap in overlapping_gaps(r['times'], windows)]
        output['streams'].append(dict(index=index, gaps_s=gap_summary(gaps), prefill_gaps_s=gap_summary(during),
                                      tokens_observed=sum(len(r['times']) for r in records),
                                      errors=[r['error'] for r in records if r['error']]))
    print(json.dumps(output, indent=2))
    return int(any(r['error'] for r in added) or any(
        r['error'] or not r['times'] for records in decoders for r in records))


if __name__ == '__main__':
    raise SystemExit(main())

