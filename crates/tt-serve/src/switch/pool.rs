//! Which cards a model is started on, and which models give way for it ([`Pool::turns`]): a function of what
//! is asked for, what runs and the time.
//!
//! Requests have their turns in the order they came. A model takes cards that are free at once, its own
//! first. Where there are none it waits for the place whose models can go the soonest, as few of them as
//! will do, each gone once it has been idle for the `hold` or the request has waited that long ([`due`]).
//! What a later request may not do is put that off: it takes what is free, but sends nobody away from a
//! place an earlier one waits for, and once that place's models take no more requests, or go, its free
//! cards are the earlier one's too.
//!
//! Cards whose server failed are `unfit` until a reset, which takes every card of the pool: a place with
//! one of them is had once every model has gone.

use std::time::Duration;

use burn_tt::LayoutSpec;
use tokio::time::Instant;

/// The cards models are placed on, in the order they are neighbours, and how long a model stays.
#[derive(Clone, Debug)]
pub(super) struct Pool {
    pub(super) cards: Vec<u16>,
    pub(super) hold: Duration,
}

/// How far a server has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Use {
    Starting,
    /// It serves since `ready`, and answers nobody since `idle`, if so.
    Ready {
        ready: Instant,
        idle: Option<Instant>,
    },
    Ending,
}

/// A server and its cards.
#[derive(Clone, Copy, Debug)]
pub(super) struct Held<'a> {
    pub(super) cards: &'a [u16],
    pub(super) at: Use,
}

/// A model that is asked for and has no server. It needs no more cards than there are (`Config::check`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Want<'a> {
    /// The cards it was written for, and how many it takes.
    pub(super) layout: &'a LayoutSpec,
    /// When the request came that has waited longest.
    pub(super) asked: Instant,
    /// The cards it was last told were to be its own, by [`Act::End`] or [`Act::Shut`].
    pub(super) place: Option<&'a [u16]>,
}

/// What is done for a [`Want`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Act {
    /// Its cards are free: start it.
    Start,
    /// Those that give way answer nobody: end them.
    End,
    /// Those that give way take no more requests.
    Shut,
    /// Nothing yet.
    Wait,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Turn {
    pub(super) act: Act,
    pub(super) cards: Vec<u16>,
    /// Who is on them, by place in the list of servers.
    pub(super) gives_way: Vec<usize>,
}

/// Whether a model that has answered everything makes room for another: it has been idle since `idle` for
/// the `hold`, or has been there since `ready` with the other waiting since `asked` for as long.
fn due(now: Instant, idle: Instant, ready: Instant, asked: Instant, hold: Duration) -> bool {
    now >= idle + hold || now >= overdue(ready, asked, hold)
}

/// From when on a model takes no more requests of its own while another waits.
fn overdue(ready: Instant, asked: Instant, hold: Duration) -> Instant {
    ready.max(asked) + hold
}

fn meet(a: &[u16], b: &[u16]) -> bool {
    a.iter().any(|c| b.contains(c))
}

/// A place a model could have, and what stands in its way.
struct Place {
    cards: Vec<u16>,
    unfit: bool,
    gives_way: Vec<usize>,
    /// All the cards that change hands for it.
    area: Vec<u16>,
}

impl Pool {
    /// The places of a model of `layout`: the cards it names, where the pool has them, then every run of as
    /// many neighbours.
    fn places(&self, layout: &LayoutSpec) -> Vec<Vec<u16>> {
        let own = Some(layout.cards.clone());
        let own = own.filter(|o| o.iter().all(|c| self.cards.contains(c)));
        let runs = self.cards.windows(layout.cards.len()).map(<[u16]>::to_vec);
        own.into_iter().chain(runs).collect()
    }

    fn place(&self, cards: Vec<u16>, held: &[Held<'_>], unfit: &[u16]) -> Place {
        let unfit = meet(&cards, unfit);
        let on = |h: &Held<'_>| unfit || meet(h.cards, &cards);
        let gives_way: Vec<usize> = (0..held.len()).filter(|&i| on(&held[i])).collect();
        let area = match unfit {
            true => self.cards.clone(),
            false => {
                let theirs = gives_way.iter().flat_map(|&i| held[i].cards);
                cards.iter().chain(theirs).copied().collect()
            }
        };
        Place {
            cards,
            unfit,
            gives_way,
            area,
        }
    }

    /// What is done for each of `wants`, which are in the order they came, with `held` running and the cards
    /// `unfit` in need of a reset.
    pub(super) fn turns(
        &self,
        now: Instant,
        wants: &[Want<'_>],
        held: &[Held<'_>],
        unfit: &[u16],
    ) -> Vec<Turn> {
        // Cards an earlier one has or is getting, and those it waits for.
        let (mut taken, mut awaited) = (Vec::new(), Vec::new());
        let mut out = Vec::with_capacity(wants.len());
        for want in wants {
            let places = self.places(want.layout).into_iter();
            let mut places: Vec<Place> =
                places.map(|cards| self.place(cards, held, unfit)).collect();
            let (act, i) = self.choose(now, want, &places, held, &taken, &awaited);
            let place = places.swap_remove(i);
            match act {
                Act::Wait => awaited.extend(&place.area),
                Act::Start | Act::End | Act::Shut => taken.extend(&place.area),
            }
            out.push(Turn {
                act,
                cards: place.cards,
                gives_way: place.gives_way,
            });
        }
        out
    }

    /// What is done for `want`, and with which of `places`.
    fn choose(
        &self,
        now: Instant,
        want: &Want<'_>,
        places: &[Place],
        held: &[Held<'_>],
        taken: &[u16],
        awaited: &[u16],
    ) -> (Act, usize) {
        let uses = |p: &Place| -> Vec<Use> { p.gives_way.iter().map(|&i| held[i].at).collect() };
        let given = |p: &Place| want.place == Some(&p.cards[..]);
        let open = |p: &Place| !meet(&p.area, taken) && !meet(&p.area, awaited);
        let may_go = |u: &Use| match *u {
            Use::Starting => false,
            Use::Ready { ready, idle } => {
                idle.is_some_and(|idle| due(now, idle, ready, want.asked, self.hold))
            }
            Use::Ending => true,
        };
        let goes_at = |u: &Use| match *u {
            // At the earliest.
            Use::Starting => now + self.hold,
            Use::Ready { ready, .. } => overdue(ready, want.asked, self.hold),
            Use::Ending => want.asked,
        };
        let goes = |p: &Place| uses(p).iter().map(goes_at).max().unwrap_or(want.asked);
        let count = |p: &Place, of: fn(&Use) -> bool| uses(p).iter().filter(|u| of(u)).count();
        let sent_away = |p: &Place| count(p, |u| *u != Use::Ending);
        let busy = |p: &Place| count(p, |u| matches!(u, Use::Ready { idle: None, .. }));
        // Of those alike the first, so that a model comes to its own cards where it can: its saved traces
        // are of these.
        let places = || places.iter().enumerate();

        let free = |p: &Place| !p.unfit && p.gives_way.is_empty() && !meet(&p.area, taken);
        if let Some((i, _)) = places().find(|(_, p)| free(p)) {
            return (Act::Start, i);
        }
        let go_now = places().filter(|(_, p)| open(p) && uses(p).iter().all(may_go));
        // While some end for it, it does not turn to others.
        let waits_on = |p: &Place| given(p) && uses(p).contains(&Use::Ending);
        if let Some((i, _)) = go_now.min_by_key(|(_, p)| (!waits_on(p), sent_away(p), p.unfit)) {
            return (Act::End, i);
        }
        let starting = |p: &Place| uses(p).contains(&Use::Starting);
        let shut = places().filter(|(_, p)| open(p) && goes(p) <= now && !starting(p));
        if let Some((i, _)) = shut.min_by_key(|(_, p)| (!given(p), busy(p), sent_away(p), p.unfit))
        {
            return (Act::Shut, i);
        }
        // Where every place is an earlier one's it waits for one all the same: later ones leave it alone.
        let soonest = places().min_by_key(|(_, p)| (!open(p), goes(p), sent_away(p)));
        (Act::Wait, soonest.map_or(0, |(i, _)| i))
    }
}

#[cfg(test)]
mod tests;
