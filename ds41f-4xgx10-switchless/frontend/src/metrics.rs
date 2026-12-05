//! Prometheus `GET /metrics` with TensorFold's `tensorfold:` series names.
//!
//! Pico publishes no counters of its own, so dashboards that read the TensorFold
//! series (for example sparkdash) cannot show its decode or prefill rate. This
//! module publishes the same names with the same meanings:
//!
//! - `generation_tokens_total`: tokens the engine produced for finished requests;
//!   `generation_tokens_running`: tokens produced so far by requests still in flight.
//!   Their sum only grows, so its difference over a poll is the live decode rate.
//! - `prompt_tokens_total` (cached tokens included) and `prompt_tokens_cached_total`.
//! - `requests_running` / `requests_waiting`, from the gate.
//! - histograms: `time_to_first_token_seconds`, `request_prefill_seconds` (the same
//!   span: Pico has no separate prefill clock), `request_latency_seconds` and
//!   `request_time_per_output_token_seconds`.
//!
//! Counts only: no prompts, token ids or client details.

use std::fmt::Write;
use std::sync::Mutex;

const TTFT_BUCKETS: &[f64] = &[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 300.0];
const LATENCY_BUCKETS: &[f64] = &[0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0];
const TPOT_BUCKETS: &[f64] = &[0.002, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0];

struct Hist {
    bounds: &'static [f64],
    /// cumulative: counts[i] = observations <= bounds[i]
    counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Hist {
    fn new(bounds: &'static [f64]) -> Hist {
        Hist { bounds, counts: vec![0; bounds.len()], sum: 0.0, count: 0 }
    }

    fn observe(&mut self, v: f64) {
        if !v.is_finite() || v < 0.0 {
            return;
        }
        for (i, &ub) in self.bounds.iter().enumerate() {
            if v <= ub {
                self.counts[i] += 1;
            }
        }
        self.sum += v;
        self.count += 1;
    }

    fn render(&self, name: &str, help: &str, out: &mut String) {
        let n = format!("tensorfold:{name}");
        let _ = writeln!(out, "# HELP {n} {help}\n# TYPE {n} histogram");
        for (i, ub) in self.bounds.iter().enumerate() {
            let _ = writeln!(out, "{n}_bucket{{le=\"{ub}\"}} {}", self.counts[i]);
        }
        let _ = writeln!(out, "{n}_bucket{{le=\"+Inf\"}} {}\n{n}_sum {}\n{n}_count {}", self.count, self.sum, self.count);
    }
}

struct State {
    gen_total: u64,
    gen_running: u64,
    prompt_total: u64,
    cached_total: u64,
    requests_total: u64,
    ttft: Hist,
    prefill: Hist,
    latency: Hist,
    tpot: Hist,
}

/// One lock for all counters, so a scrape never sees a finishing request's tokens
/// in both (or neither) of `generation_tokens_total` and `generation_tokens_running`.
pub struct Metrics {
    st: Mutex<State>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Metrics {
        Metrics {
            st: Mutex::new(State {
                gen_total: 0,
                gen_running: 0,
                prompt_total: 0,
                cached_total: 0,
                requests_total: 0,
                ttft: Hist::new(TTFT_BUCKETS),
                prefill: Hist::new(TTFT_BUCKETS),
                latency: Hist::new(LATENCY_BUCKETS),
                tpot: Hist::new(TPOT_BUCKETS),
            }),
        }
    }

    /// The engine sent `n` tokens for a request in flight.
    pub fn tokens(&self, n: u64) {
        self.st.lock().unwrap().gen_running += n;
    }

    /// A request finished normally. `produced` is every token the engine sent for it
    /// (the sum of its `tokens` calls); `ttft` is None when no token came.
    pub fn finish(&self, produced: u64, prompt: u64, cached: u64, ttft: Option<f64>, total: f64) {
        let mut s = self.st.lock().unwrap();
        s.gen_running = s.gen_running.saturating_sub(produced);
        s.gen_total += produced;
        s.prompt_total += prompt;
        s.cached_total += cached.min(prompt);
        s.requests_total += 1;
        s.latency.observe(total);
        if let Some(t) = ttft {
            s.ttft.observe(t);
            s.prefill.observe(t);
            if produced > 1 && total > t {
                s.tpot.observe((total - t) / (produced - 1) as f64);
            }
        }
    }

    /// A request ended without a normal finish (client gone, engine error): its tokens
    /// were still produced, so they move to the total; no timing is recorded.
    pub fn abandon(&self, produced: u64) {
        let mut s = self.st.lock().unwrap();
        s.gen_running = s.gen_running.saturating_sub(produced);
        s.gen_total += produced;
    }

    pub fn render(&self, running: u64, waiting: u64) -> String {
        let s = self.st.lock().unwrap();
        let mut out = String::with_capacity(4096);
        let mut c = |name: &str, kind: &str, help: &str, v: u64| {
            let _ = writeln!(out, "# HELP tensorfold:{name} {help}\n# TYPE tensorfold:{name} {kind}\ntensorfold:{name} {v}");
        };
        c("generation_tokens_total", "counter", "Tokens produced for finished requests.", s.gen_total);
        c("generation_tokens_running", "gauge", "Tokens produced so far by requests in flight.", s.gen_running);
        c("prompt_tokens_total", "counter", "Prompt tokens of finished requests, cached included.", s.prompt_total);
        c("prompt_tokens_cached_total", "counter", "Prompt tokens served from the prompt cache.", s.cached_total);
        c("request_success_total", "counter", "Requests that finished normally.", s.requests_total);
        c("requests_running", "gauge", "Requests in flight.", running);
        c("requests_waiting", "gauge", "Requests waiting at the gate.", waiting);
        s.ttft.render("time_to_first_token_seconds", "Time to first token.", &mut out);
        s.prefill.render("request_prefill_seconds", "Prefill time (time to first token; no separate clock).", &mut out);
        s.latency.render("request_latency_seconds", "End-to-end request time.", &mut out);
        s.tpot.render("request_time_per_output_token_seconds", "Decode time per output token after the first.", &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_moves_to_total_on_finish() {
        let m = Metrics::new();
        m.tokens(10);
        m.tokens(5);
        let r = m.render(1, 0);
        assert!(r.contains("tensorfold:generation_tokens_running 15\n"));
        assert!(r.contains("tensorfold:generation_tokens_total 0\n"));
        assert!(r.contains("tensorfold:requests_running 1\n"));
        m.finish(15, 1000, 900, Some(0.5), 2.0);
        let r = m.render(0, 0);
        assert!(r.contains("tensorfold:generation_tokens_running 0\n"));
        assert!(r.contains("tensorfold:generation_tokens_total 15\n"));
        assert!(r.contains("tensorfold:prompt_tokens_total 1000\n"));
        assert!(r.contains("tensorfold:prompt_tokens_cached_total 900\n"));
        assert!(r.contains("tensorfold:request_prefill_seconds_count 1\n"));
        assert!(r.contains("tensorfold:request_time_per_output_token_seconds_count 1\n"));
        assert!(r.contains("tensorfold:time_to_first_token_seconds_bucket{le=\"0.5\"} 1\n"));
        assert!(r.contains("tensorfold:time_to_first_token_seconds_bucket{le=\"0.25\"} 0\n"));
        assert!(r.contains("tensorfold:time_to_first_token_seconds_bucket{le=\"+Inf\"} 1\n"));
    }

    #[test]
    fn an_abandoned_request_keeps_its_tokens_but_no_timing() {
        let m = Metrics::new();
        m.tokens(7);
        m.abandon(7);
        let r = m.render(0, 0);
        assert!(r.contains("tensorfold:generation_tokens_total 7\n"));
        assert!(r.contains("tensorfold:generation_tokens_running 0\n"));
        assert!(r.contains("tensorfold:request_latency_seconds_count 0\n"));
    }

    #[test]
    fn cached_never_exceeds_prompt() {
        let m = Metrics::new();
        m.finish(0, 10, 50, None, 0.1);
        assert!(m.render(0, 0).contains("tensorfold:prompt_tokens_cached_total 10\n"));
    }
}
