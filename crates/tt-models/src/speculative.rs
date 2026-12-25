//! Greedy speculative decoding, for any target and any draft (Inkling's:
//! `crates/tt-models/src/inkling/README.md`).
//!
//! A round: the draft proposes `k` tokens after the anchor (the last token chosen, not yet in the
//! target); the target takes `[anchor, d1..dk]` in one pass and returns its greedy choice after each
//! row; the longest prefix of drafts that matches those choices is accepted, and the target's choice
//! after the last accepted row is the next anchor (the bonus). A round so commits between one and
//! `k + 1` tokens, every one the target's own greedy choice given the tokens before it, so the
//! output is plain greedy decoding's wherever the target's multi-row pass chooses as its one-row
//! steps do (eager models compose the same arithmetic; a card's traced verify is a separate gate).
//!
//! The target is rolled back to the committed length after each round ([`Verifier::rollback`]),
//! and the draft is given the target's features of the committed rows only ([`Drafter::commit`]).

/// What a target's pass over some tokens returns.
pub struct Extended<F> {
    /// The greedy choice after each token, one a token.
    pub next: Vec<i32>,
    /// The features the draft reads, one row a token ([`Drafter::commit`] takes a prefix).
    pub features: F,
}

/// The model being decoded: it appends tokens and can forget the tail.
pub trait Verifier {
    type Features;

    /// Tokens held.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append `tokens` and return the greedy choice after each, with their features.
    fn extend(&mut self, tokens: &[i32]) -> Extended<Self::Features>;

    /// Keep the first `len` tokens only. `len` is at least the length before the last
    /// [`Self::extend`]: a round rolls back only into its own pass.
    fn rollback(&mut self, len: usize);
}

/// The model that proposes tokens.
pub trait Drafter<F> {
    /// Take the first `rows` rows of `features`, the target's for the tokens just committed (the
    /// positions after those the draft already holds).
    fn commit(&mut self, features: &F, rows: usize);

    /// `k` tokens to follow `anchor`, which sits at `position` (the committed length).
    fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32>;
}

/// The result of [`speculate`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Speculation {
    /// The tokens chosen after the prompt, as many as asked for.
    pub tokens: Vec<i32>,
    /// Drafts accepted in each round, `0..=k`. A round commits one more than its entry.
    pub accepted: Vec<usize>,
}

impl Speculation {
    /// Tokens committed a target pass after the prompt's: the mean of `accepted + 1`.
    pub fn tokens_per_verify(&self) -> f64 {
        if self.accepted.is_empty() {
            return 0.0;
        }
        let total: usize = self.accepted.iter().map(|a| a + 1).sum();
        total as f64 / self.accepted.len() as f64
    }
}

/// Greedy decoding of `steps` tokens after `prompt`, `k` drafts a round.
pub fn speculate<V: Verifier, D: Drafter<V::Features>>(
    target: &mut V,
    drafter: &mut D,
    prompt: &[i32],
    steps: usize,
    k: usize,
) -> Speculation {
    assert!(!prompt.is_empty() && steps >= 1 && k >= 1);
    assert!(target.is_empty(), "the target starts empty");
    let first = target.extend(prompt);
    drafter.commit(&first.features, prompt.len());
    let mut anchor = *first.next.last().expect("a choice after the prompt");
    let mut out = Speculation::default();
    out.tokens.push(anchor);
    while out.tokens.len() < steps {
        let position = target.len();
        let drafts = drafter.propose(anchor, position, k);
        assert_eq!(drafts.len(), k, "the draft proposes k tokens");
        let mut window = Vec::with_capacity(k + 1);
        window.push(anchor);
        window.extend_from_slice(&drafts);
        let pass = target.extend(&window);
        let accepted = drafts
            .iter()
            .zip(&pass.next)
            .take_while(|(d, t)| d == t)
            .count();
        // The anchor and the accepted drafts are now in the target; the rest are rolled back.
        target.rollback(position + accepted + 1);
        drafter.commit(&pass.features, accepted + 1);
        out.tokens.extend_from_slice(&drafts[..accepted]);
        anchor = pass.next[accepted];
        out.tokens.push(anchor);
        out.accepted.push(accepted);
    }
    out.tokens.truncate(steps);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A target over a fixed rule: the next token is `f(last)`.
    struct Rule {
        held: Vec<i32>,
        f: fn(i32) -> i32,
    }

    impl Verifier for Rule {
        type Features = ();
        fn len(&self) -> usize {
            self.held.len()
        }
        fn extend(&mut self, tokens: &[i32]) -> Extended<()> {
            self.held.extend_from_slice(tokens);
            Extended {
                next: tokens.iter().map(|&t| (self.f)(t)).collect(),
                features: (),
            }
        }
        fn rollback(&mut self, len: usize) {
            self.held.truncate(len);
        }
    }

    /// A draft that is right the first `right` tokens of a round, then wrong.
    struct Partly {
        f: fn(i32) -> i32,
        right: usize,
    }

    impl Drafter<()> for Partly {
        fn commit(&mut self, _: &(), _: usize) {}
        fn propose(&mut self, anchor: i32, _: usize, k: usize) -> Vec<i32> {
            let mut t = anchor;
            (0..k)
                .map(|i| {
                    t = (self.f)(t);
                    if i < self.right {
                        t
                    } else {
                        -1
                    }
                })
                .collect()
        }
    }

    fn plain(prompt: &[i32], steps: usize, f: fn(i32) -> i32) -> Vec<i32> {
        let mut t = *prompt.last().unwrap();
        (0..steps)
            .map(|_| {
                t = f(t);
                t
            })
            .collect()
    }

    #[test]
    fn every_acceptance_gives_the_greedy_tokens() {
        let f: fn(i32) -> i32 = |t| (t * 7 + 3) % 101;
        let prompt = [5, 9, 2];
        for k in 1..=7 {
            for right in 0..=k {
                let mut target = Rule {
                    held: Vec::new(),
                    f,
                };
                let mut draft = Partly { f, right };
                let s = speculate(&mut target, &mut draft, &prompt, 40, k);
                assert_eq!(s.tokens, plain(&prompt, 40, f), "k {k}, right {right}");
                assert!(
                    s.accepted.iter().all(|&a| a == right),
                    "k {k}, right {right}"
                );
                // The target holds the prompt and what it committed, the last anchor excepted.
                let committed = prompt.len() + s.accepted.iter().map(|a| a + 1).sum::<usize>();
                assert_eq!(target.held.len(), committed);
            }
        }
    }
}
