use super::*;

const HOLD: u64 = 300;

fn pool(cards: &[u16]) -> Pool {
    Pool {
        cards: cards.to_vec(),
        hold: Duration::from_secs(HOLD),
    }
}

/// A clock in seconds.
struct Clock(Instant);

impl Clock {
    fn new() -> Self {
        Clock(Instant::now())
    }

    fn at(&self, secs: u64) -> Instant {
        self.0 + Duration::from_secs(secs)
    }

    /// Ready since, and idle since if it is.
    fn ready(&self, ready: u64, idle: Option<u64>) -> Use {
        Use::Ready {
            ready: self.at(ready),
            idle: idle.map(|i| self.at(i)),
        }
    }
}

fn layout(s: &str) -> LayoutSpec {
    LayoutSpec::parse(s).unwrap()
}

fn held(cards: &[u16], at: Use) -> Held<'_> {
    Held { cards, at }
}

fn turn(act: Act, cards: &[u16], gives_way: &[usize]) -> Turn {
    Turn {
        act,
        cards: cards.to_vec(),
        gives_way: gives_way.to_vec(),
    }
}

/// What is done at `now` for the models of `layouts`, asked for at the seconds beside them.
fn turns(
    pool: &Pool,
    (clock, now): (&Clock, u64),
    wants: &[(&str, u64)],
    held: &[Held<'_>],
    unfit: &[u16],
) -> Vec<Turn> {
    let layouts: Vec<LayoutSpec> = wants.iter().map(|(l, _)| layout(l)).collect();
    let wants = layouts.iter().zip(wants).map(|(layout, (_, asked))| Want {
        layout,
        asked: clock.at(*asked),
        place: None,
    });
    let wants: Vec<Want<'_>> = wants.collect();
    pool.turns(clock.at(now), &wants, held, unfit)
}

#[test]
fn a_model_makes_room_when_idle_or_when_another_has_waited() {
    let t = Clock::new();
    let hold = Duration::from_secs(HOLD);
    let due = |now, idle, ready, asked| due(t.at(now), t.at(idle), t.at(ready), t.at(asked), hold);
    // Idle since 100, there since 0; the other asked at 390.
    assert!(!due(399, 100, 0, 390));
    assert!(due(400, 100, 0, 390));
    // Idle for a moment only, but the other has waited since 90.
    assert!(!due(389, 380, 0, 90));
    assert!(due(390, 380, 0, 90));
    // The time the other waited while this one was loaded does not count.
    assert!(!due(700, 699, 600, 90));
    assert!(due(900, 899, 600, 90));
}

#[test]
fn a_model_takes_free_cards_its_own_first_and_sends_nobody_away() {
    let t = Clock::new();
    let two = pool(&[0, 1]);
    let at = |now| (&t, now);
    assert_eq!(
        turns(&two, at(0), &[("1", 0)], &[], &[]),
        [turn(Act::Start, &[1], &[])]
    );
    // Its own is another's, busy or long idle: it goes beside it.
    for idle in [None, Some(0)] {
        let other = [held(&[0], t.ready(0, idle))];
        assert_eq!(
            turns(&two, at(9000), &[("0", 9000)], &other, &[]),
            [turn(Act::Start, &[1], &[])]
        );
    }
    // Two at once, of the same card, and a third that has to wait.
    let three = [("0", 0), ("0", 0), ("0", 0)];
    let got = turns(&two, at(0), &three, &[], &[]);
    assert_eq!(got[0], turn(Act::Start, &[0], &[]));
    assert_eq!(got[1], turn(Act::Start, &[1], &[]));
    assert_eq!(got[2].act, Act::Wait);
    // Four cards: two models of two, whichever two each was written for.
    let four = pool(&[0, 1, 2, 3]);
    let other = [held(&[0, 1], t.ready(0, None))];
    assert_eq!(
        turns(&four, at(1), &[("tp:0,1", 1)], &other, &[]),
        [turn(Act::Start, &[2, 3], &[])]
    );
    // Neighbours only: of 0 and 2 no pair is made.
    let apart = [
        held(&[1], t.ready(0, Some(0))),
        held(&[3], t.ready(0, None)),
    ];
    assert_eq!(
        turns(&four, at(1), &[("tp:0,1", 1)], &apart, &[])[0].act,
        Act::Wait
    );
    // In the order its file gives them.
    assert_eq!(
        turns(&two, at(0), &[("tp:1,0", 0)], &[], &[]),
        [turn(Act::Start, &[1, 0], &[])]
    );
    // Cards that are not the pool's stand for as many that are.
    assert_eq!(
        turns(&pool(&[2, 3]), at(0), &[("tp:0,1", 0)], &[], &[]),
        [turn(Act::Start, &[2, 3], &[])]
    );
}

#[test]
fn the_fewest_that_will_do_give_way_and_only_when_due() {
    let t = Clock::new();
    let four = pool(&[0, 1, 2, 3]);
    let servers = [
        held(&[0], t.ready(0, Some(10))),
        held(&[1], t.ready(0, Some(10))),
        held(&[2, 3], t.ready(0, Some(20))),
    ];
    let at = |now, wants: &[(&str, u64)]| turns(&four, (&t, now), wants, &servers, &[]);
    // At 309 nobody has been idle for the hold, at 310 the first two have, at 320 one server will do.
    assert_eq!(at(309, &[("tp:0,1", 200)])[0].act, Act::Wait);
    assert_eq!(
        at(310, &[("tp:0,1", 200)]),
        [turn(Act::End, &[0, 1], &[0, 1])]
    );
    assert_eq!(at(320, &[("tp:0,1", 200)]), [turn(Act::End, &[2, 3], &[2])]);
    // One card: of one server of one and one of two its own counts.
    assert_eq!(at(320, &[("1", 200)]), [turn(Act::End, &[1], &[1])]);
    // A busy one is shut once the other has waited, the idle ones first.
    let servers = [
        held(&[0], t.ready(0, None)),
        held(&[1], t.ready(0, Some(399))),
    ];
    let two = pool(&[0, 1]);
    let at = |now, l| turns(&two, (&t, now), &[(l, 100)], &servers, &[]).remove(0);
    assert_eq!(at(399, "0").act, Act::Wait);
    assert_eq!(at(400, "0"), turn(Act::End, &[1], &[1]));
    assert_eq!(at(400, "tp:0,1"), turn(Act::Shut, &[0, 1], &[0, 1]));
    // One that loads is not stopped.
    let servers = [held(&[0], Use::Starting), held(&[1], t.ready(0, Some(0)))];
    let got = turns(&two, (&t, 9000), &[("tp:0,1", 0)], &servers, &[]);
    assert_eq!(got[0].act, Act::Wait);
}

#[test]
fn a_model_keeps_to_the_place_that_is_emptied_for_it() {
    let t = Clock::new();
    let two = pool(&[0, 1]);
    let (own, place) = (layout("0"), [1]);
    let want = [Want {
        layout: &own,
        asked: t.at(100),
        place: Some(&place),
    }];
    // The one on card 1 ends; that on card 0 could be sent away now, and is not.
    let servers = [held(&[0], t.ready(0, Some(0))), held(&[1], Use::Ending)];
    let end = [turn(Act::End, &[1], &[1])];
    assert_eq!(two.turns(t.at(500), &want, &servers, &[]), end);
    // Shut, and busy for long: it stays shut, though the other became as overdue.
    let servers = [held(&[0], t.ready(0, None)), held(&[1], t.ready(0, None))];
    let shut = [turn(Act::Shut, &[1], &[1])];
    assert_eq!(two.turns(t.at(500), &want, &servers, &[]), shut);
    // But what is free is taken.
    let start = [turn(Act::Start, &[0], &[])];
    assert_eq!(two.turns(t.at(500), &want, &servers[1..], &[]), start);
}

#[test]
fn a_later_request_takes_what_is_free_and_puts_no_earlier_one_off() {
    let t = Clock::new();
    let two = pool(&[0, 1]);
    // The first wants both cards, and waits for the one on card 0.
    let wants = [("tp:0,1", 100), ("0", 200)];
    let servers = [held(&[0], t.ready(0, None))];
    let got = turns(&two, (&t, 300), &wants, &servers, &[]);
    assert_eq!(got[0], turn(Act::Wait, &[0, 1], &[0]));
    assert_eq!(got[1], turn(Act::Start, &[1], &[]));
    // Once that one is shut, the free card is kept.
    let got = turns(&two, (&t, 400), &wants, &servers, &[]);
    assert_eq!(got[0].act, Act::Shut);
    assert_eq!(got[1].act, Act::Wait);
    // It would send the idle one away, and the first would wait for it in its turn.
    let servers = [
        held(&[0], t.ready(0, Some(0))),
        held(&[1], t.ready(90, None)),
    ];
    let got = turns(&two, (&t, 350), &wants, &servers, &[]);
    assert_eq!([got[0].act, got[1].act], [Act::Wait, Act::Wait]);
    // Alone it does.
    let got = turns(&two, (&t, 350), &wants[1..], &servers, &[]);
    assert_eq!(got[0], turn(Act::End, &[0], &[0]));
}

#[test]
fn cards_to_be_reset_are_had_when_every_model_has_gone() {
    let t = Clock::new();
    let three = pool(&[0, 1, 2]);
    let servers = [held(&[1], t.ready(0, Some(0)))];
    // Another is free: no reset is needed.
    let got = turns(&three, (&t, 10), &[("0", 10)], &servers, &[0]);
    assert_eq!(got, [turn(Act::Start, &[2], &[])]);
    // Nor is one that needs it to be had before, though nobody has it.
    let got = turns(&three, (&t, 10), &[("0", 10)], &[], &[0, 1, 2]);
    assert_eq!(got, [turn(Act::End, &[0], &[])]);
    // None is, and the model beside it is not due: nothing is done to it.
    let two = pool(&[0, 1]);
    let got = turns(&two, (&t, 10), &[("0", 10)], &servers, &[0]);
    assert_eq!(got[0].act, Act::Wait);
    // It goes as for a request for its own card, and its card is the one that needs no reset.
    let got = turns(&two, (&t, 300), &[("0", 10)], &servers, &[0]);
    assert_eq!(got, [turn(Act::End, &[1], &[0])]);
    // A model of both has every server of the pool give way, and nobody starts meanwhile.
    let servers = [held(&[2], t.ready(0, None))];
    let wants = [("tp:0,1", 10), ("0", 20)];
    let got = turns(&three, (&t, 310), &wants, &servers, &[1]);
    assert_eq!(got[0], turn(Act::Shut, &[0, 1], &[0]));
    assert_eq!(got[1].act, Act::Wait);
}

/// Numbers that look random, the same every time.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 33) % n
    }
}

/// A server of the [simulation](every_request_is_served_and_no_card_has_two_servers).
struct Simulated {
    model: usize,
    cards: Vec<u16>,
    at: Use,
    /// Until when it loads, or takes to stop, or answers.
    until: u64,
}

/// Sixty pools of one to four cards over an hour each: models of one, two and four cards that load,
/// answer, fail and stop, asked for without end. No card has two servers, one that needs a reset has none
/// until then, a reset takes no card from anyone, and every request is served within a bound.
#[test]
fn every_request_is_served_and_no_card_has_two_servers() {
    let t = Clock::new();
    let (hold, load, reply) = (60, 40, 50);
    let (mut starts, mut resets, mut together, mut longest) = (0, 0, 0, 0);
    for seed in 0..60 {
        let mut dice = Dice(seed * 7919 + 1);
        let n = 1 + dice.below(4) as u16;
        let pool = Pool {
            cards: (0..n).collect(),
            hold: Duration::from_secs(hold),
        };
        let fits = |l: &LayoutSpec| l.cards.len() <= usize::from(n);
        let layouts = ["0", "tp:0,1", "0", "1", "pp:0,1,2,3", "3", "pp:1,2"];
        let layouts: Vec<LayoutSpec> = layouts.map(layout).into_iter().filter(fits).collect();
        // Since when each model is asked for, and the cards it was given.
        let mut asked: Vec<Option<u64>> = vec![None; layouts.len()];
        let mut given: Vec<Option<Vec<u16>>> = vec![None; layouts.len()];
        let mut servers: Vec<Simulated> = Vec::new();
        let mut unfit: Vec<u16> = Vec::new();
        for now in 0..4000 {
            // What ends, comes, or has answered.
            servers.retain_mut(|s| {
                let fails = dice.below(4000) == 0;
                match s.at {
                    _ if fails => unfit.extend(&s.cards),
                    Use::Ending if now >= s.until => return false,
                    Use::Starting if now >= s.until => {
                        s.until = now + 1 + dice.below(reply);
                        s.at = t.ready(now, None);
                        let waited = now - asked[s.model].take().unwrap_or(now);
                        longest = longest.max(waited);
                    }
                    Use::Ready { ready, idle: None } if now >= s.until => {
                        let idle = Some(t.at(now));
                        s.at = Use::Ready { ready, idle };
                    }
                    _ => {}
                }
                !fails
            });
            if servers.is_empty() && !unfit.is_empty() {
                unfit.clear();
                resets += 1;
            }
            let who = dice.below(3 * layouts.len() as u64) as usize;
            if who < layouts.len() {
                asked[who].get_or_insert(now);
            }
            let there = |m: usize| servers.iter().any(|s| s.model == m);
            let wanted = (0..layouts.len()).filter(|&m| !there(m));
            let mut wanted: Vec<(u64, usize)> =
                wanted.filter_map(|m| Some((asked[m]?, m))).collect();
            wanted.sort_unstable();
            let wants = wanted.iter().map(|&(at, m)| Want {
                layout: &layouts[m],
                asked: t.at(at),
                place: given[m].as_deref(),
            });
            let wants: Vec<Want<'_>> = wants.collect();
            let held = servers.iter().map(|s| held(&s.cards, s.at));
            let turns = pool.turns(t.at(now), &wants, &held.collect::<Vec<_>>(), &unfit);
            let shut = turns.iter().filter(|t| t.act != Act::Wait);
            let shut: Vec<usize> = shut.flat_map(|t| t.gives_way.clone()).collect();
            for (i, s) in servers.iter_mut().enumerate() {
                let Use::Ready { ready, .. } = s.at else {
                    assert!(s.at == Use::Ending || !shut.contains(&i), "stopped loading");
                    continue;
                };
                if !shut.contains(&i) && asked[s.model].take().is_some() {
                    s.at = Use::Ready { ready, idle: None };
                    s.until = now + 1 + dice.below(reply);
                }
            }
            given.fill(None);
            for (turn, &(_, model)) in turns.into_iter().zip(&wanted) {
                match turn.act {
                    Act::Wait => continue,
                    Act::End => {
                        for &i in &turn.gives_way {
                            let s = &mut servers[i];
                            let idle = matches!(s.at, Use::Ready { idle: Some(_), .. });
                            assert!(idle || s.at == Use::Ending, "cut in a reply");
                            if idle {
                                (s.at, s.until) = (Use::Ending, now + 1 + dice.below(10));
                            }
                        }
                    }
                    Act::Shut => {}
                    Act::Start => {
                        let of = &turn.cards;
                        assert!(!meet(of, &unfit), "{of:?} need a reset");
                        assert!(servers.iter().all(|s| !meet(&s.cards, of)), "{of:?} twice");
                        starts += 1;
                        servers.push(Simulated {
                            model,
                            cards: turn.cards,
                            at: Use::Starting,
                            until: now + 1 + dice.below(load),
                        });
                        continue;
                    }
                }
                given[model] = Some(turn.cards);
            }
            together = together.max(servers.len());
        }
    }
    println!("{starts} starts, {resets} resets, {together} at once, waited {longest} s at most");
    assert!(starts > 1000 && resets > 50 && together == 4);
    // At most each of the seven models has its turn before, each a hold, a reply, a stop and a load long.
    let turn = hold + reply + 10 + load;
    assert!(longest < 7 * turn, "waited {longest} s");
}
