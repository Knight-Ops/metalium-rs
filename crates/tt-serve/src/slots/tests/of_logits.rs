//! Replies whose logits are asked for: a presence penalty, and how likely each token was.

use tt_models::generate::likely;

use super::*;
use crate::engine::OfLogits;

/// What `ask` must be answered, a token at a time by the rule itself: of the logits after all there is so
/// far, less the penalty for each token the reply has said, one draw.
fn by_hand(a: &Ask, asks: OfLogits, max_len: usize) -> Vec<Event> {
    let mut rows: Vec<i32> = a.prompt.iter().map(|&t| t as i32).collect();
    let mut draws = Draws::new(match a.sampler {
        Sampler::Sample { seed, .. } => seed,
        Sampler::Greedy => 0,
    });
    let (mut events, mut said) = (Vec::new(), Vec::new());
    while said.len() < a.max_tokens && rows.len() <= max_len {
        let of = logits(&rows);
        let mut less = of.clone();
        for t in 0..VOCAB as u32 {
            if said.contains(&t) {
                less[t as usize] -= asks.presence_penalty;
            }
        }
        let t = choose_on_host(&[&less], &a.sampler, draws.uniform()) as u32;
        if t == STOP {
            events.push(Event::End(Finish::Stop));
            return events;
        }
        // Of the model's own logits: a penalty does not make a token less likely to the model.
        events.extend(asks.logprobs.map(|n| Event::Likely(likely(&of, t, n))));
        events.push(Event::Token(t));
        rows.push(t as i32);
        said.push(t);
    }
    events.push(Event::End(Finish::Length));
    events
}

const PENALTIES: [OfLogits; 4] = [
    OfLogits {
        presence_penalty: 1.5,
        logprobs: None,
    },
    OfLogits {
        presence_penalty: 2.0,
        logprobs: Some(3),
    },
    // It says again what it has said.
    OfLogits {
        presence_penalty: -2.0,
        logprobs: Some(0),
    },
    OfLogits {
        presence_penalty: 0.0,
        logprobs: Some(5),
    },
];

/// Of each way a decoder works: some with drafts, of which several are accepted in one pass. Each reply is the
/// one made by hand a token at a time, drawn ones to the seed too; those of requests beside them that ask
/// nothing of the logits are what they were.
#[test]
fn a_penalty_counts_every_token_the_reply_holds_by_then() {
    for slots in 1..=3 {
        for block in [1, 4] {
            for (in_place, pipeline, keeps) in [
                (false, false, false),
                (false, false, true),
                (true, false, false),
                (true, true, false),
            ] {
                let asks = mixed_asks()
                    .into_iter()
                    .chain((1..=9).map(|i| ask(i, 9, 40)));
                let asks: Vec<Ask> = asks.collect();
                let mut d = Script::new(slots, 8, &[128], 128);
                (d.block, d.in_place, d.keeps) = (block, in_place, keeps);
                d.under_way = pipeline.then(|| RefCell::new(None));
                let (tx, jobs) = mpsc::channel();
                let mut replies = Vec::new();
                for (i, a) in asks.iter().chain(&asks).enumerate() {
                    // One in five asks nothing.
                    let of = PENALTIES.get(i % 5).copied();
                    // A draft that is dropped has drawn: of one that asks nothing only greedy replies are
                    // the same with drafts as without.
                    let plain = of.is_none_or(|of| of.presence_penalty == 0.0);
                    if plain && block > 1 && a.sampler != Sampler::Greedy {
                        continue;
                    }
                    let (mut job, rx) = a.job();
                    job.of_logits = of.unwrap_or_default();
                    tx.send(job).unwrap();
                    replies.push((a, of, rx));
                }
                drop(tx);
                d.serve(jobs, Policy::default());
                let how = format!("{slots} slots, {block} tokens, {in_place}, {pipeline}, {keeps}");
                let (mut changed, mut said) = (0, 0);
                for (a, of, mut rx) in replies {
                    let got = drain(&mut rx);
                    let plain = alone(a, d.max_len());
                    let want = match of {
                        Some(of) => by_hand(a, of, d.max_len()),
                        None => plain.clone(),
                    };
                    assert_eq!(got, want, "{how}: {of:?}, {a:?}");
                    let tokens = |e: &[Event]| -> Vec<Event> {
                        let all = e.iter().filter(|e| matches!(e, Event::Token(_)));
                        all.cloned().collect()
                    };
                    changed += usize::from(tokens(&got) != tokens(&plain));
                    said += tokens(&got).len();
                }
                assert!(changed > 10 && d.read_back.get() > 200, "{how}: {changed}");
                if block > 1 && !pipeline {
                    // Accepted drafts stay accepted: fewer steps than tokens.
                    let calls = d.calls.borrow();
                    let steps = calls.iter().filter_map(|c| match c {
                        Call::Step(fed) => Some(fed.iter().flatten().count()),
                        _ => None,
                    });
                    let steps: usize = steps.sum();
                    assert!(steps * 10 < said * 9, "{how}: {steps} steps, {said} tokens");
                }
            }
        }
    }
}

/// Held to rules as well, every token is one they allow, the best by the logits less the penalty.
#[test]
fn a_penalty_holds_among_the_tokens_that_rules_allow() {
    let mut all = 0;
    for (block, seed) in [1, 4]
        .into_iter()
        .flat_map(|b| (1..9).map(move |s| (b, 3 * s)))
    {
        let a = ask(seed, 9, 60);
        let mut d = Script::new(1, 8, &[128], 128);
        d.block = block;
        let (tx, jobs) = mpsc::channel();
        let (mut job, mut rx) = a.job();
        job.rules = Some(rules::threes());
        job.of_logits.presence_penalty = 2.0;
        tx.send(job).unwrap();
        drop(tx);
        d.serve(jobs, Policy::default());
        let mut rows: Vec<i32> = a.prompt.iter().map(|&t| t as i32).collect();
        let mut said: Vec<u32> = Vec::new();
        for e in drain(&mut rx) {
            let mut less = logits(&rows);
            for t in 0..VOCAB as u32 {
                if said.contains(&t) {
                    less[t as usize] -= 2.0;
                }
            }
            let third = |t: &usize| t / 20 == said.len() % 3;
            let best = (0..VOCAB as usize).filter(third);
            let best = best.reduce(|a, b| if less[b] > less[a] { b } else { a });
            let t = match e {
                Event::Token(t) => t,
                Event::End(Finish::Stop) => STOP,
                _ => break,
            };
            assert_eq!(Some(t as usize), best, "after {said:?}");
            rows.push(t as i32);
            said.push(t);
        }
        all += said.len();
        assert_eq!(d.again.get(), 0, "the row that was read is chosen from");
    }
    assert!(all > 200, "{all}");
}

/// A decoder that gives no logits fails the request that asks for them, and no other.
#[test]
fn a_decoder_without_logits_fails_only_who_asks_for_them() {
    struct Without(Script);
    impl SlotDecoder for Without {
        fn slots(&self) -> usize {
            self.0.slots()
        }
        fn max_len(&self) -> usize {
            self.0.max_len()
        }
        fn chunk_rows(&self) -> usize {
            self.0.chunk_rows()
        }
        fn chunk(
            &self,
            staging: usize,
            tokens: &[i32],
            start: usize,
            last: Option<Pick<'_>>,
            go_on: &dyn Fn() -> bool,
        ) -> Result<Prompted<Option<i32>>, GenerateError> {
            self.0.chunk(staging, tokens, start, last, go_on)
        }
        fn commit(&self, staging: usize, slot: usize, len: usize) -> Result<(), GenerateError> {
            self.0.commit(staging, slot, len)
        }
        fn step(
            &self,
            tokens: &[i32],
            positions: &[usize],
            picks: &mut [Option<Pick<'_>>],
        ) -> Result<Vec<Vec<i32>>, GenerateError> {
            self.0.step(tokens, positions, picks)
        }
    }
    let d = Without(Script::new(2, 8, &[128], 128));
    let (tx, jobs) = mpsc::channel();
    let asks = [ask(3, 9, 20), ask(6, 9, 20)];
    let [(mut job, mut asked), (other, mut rx)] = [asks[0].job(), asks[1].job()];
    job.of_logits = PENALTIES[1];
    tx.send(job).unwrap();
    tx.send(other).unwrap();
    drop(tx);
    run_by(&d, jobs, Policy::default(), &|| d.0.clock.get(), &|_| None).unwrap();
    assert!(
        matches!(&drain(&mut asked)[..], [Event::Failed(e)] if e.contains("no logits")),
        "the request that asked"
    );
    assert_eq!(drain(&mut rx), alone(&asks[1], 128));
}
