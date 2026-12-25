//! Past sequences kept on the card beside the one a cache holds, so that conversations taking turns each
//! go on from their own ([`Saved`]). Which are kept is [`PrefixStore`]'s; here are the tensors.
//!
//! After a prompt is read, the chunks of it not yet kept are copied out of the cache a page each, and the
//! running state at its last boundaries a mark each ([`crate::generate::FixedShapeCache::running`]). A
//! prompt that begins as a kept one is given those rows back and goes on there, as one after its own
//! last turn does ([`Kept`]): the same tokens at the same positions in the same chunks, so the same
//! bits. A reply's own tokens are read again as part of the next prompt.

use burn_tt::{SharedStateTraces, TtDevice, TtTensor};

use crate::generate::{float_input, FixedShapeCache, GenerateError, Kept, Key, TracedBackend};
use crate::prefix_store::{Found, PrefixStore, Save};

/// How a state tensor of a row a position lies: `[heads, rows, cols]`, `chunk` of each head's rows a
/// chunk of positions.
struct Lies {
    i: usize,
    heads: usize,
    rows: usize,
    chunk: usize,
}

/// One cache's pages and marks: `[page][tensor]`, `[mark][tensor]`.
pub(crate) struct Pages {
    lies: Vec<Lies>,
    pages: Vec<Vec<TtTensor>>,
    marks: Vec<Vec<TtTensor>>,
}

/// What a page and a mark of a cache are made of: each tensor's shape and dtype.
pub(crate) struct PageShapes {
    lies: Vec<Lies>,
    page: Vec<([usize; 4], burn::tensor::DType)>,
    mark: Vec<([usize; 4], burn::tensor::DType)>,
}

impl PageShapes {
    /// `None` where a chunk of `chunk` positions is not whole tile rows of every tensor.
    pub(crate) fn of<B: TracedBackend, C: FixedShapeCache<B>>(
        cache: &C,
        chunk: usize,
    ) -> Option<Self> {
        let (running, state, max_len) = (cache.running(), cache.state(), cache.max_len());
        let passing = cache.passing();
        let (mut lies, mut page) = (Vec::new(), Vec::new());
        for (i, t) in state.iter().enumerate() {
            if running.contains(&i) || passing.contains(&i) {
                continue;
            }
            let [one, heads, rows, cols] = t.dims();
            let a_chunk = rows * chunk / max_len;
            if one != 1 || rows * chunk % max_len != 0 || a_chunk == 0 || a_chunk % 32 != 0 {
                return None;
            }
            lies.push(Lies {
                i,
                heads,
                rows,
                chunk: a_chunk,
            });
            page.push(([1, heads, a_chunk, cols], t.dtype()));
        }
        let mark = running
            .iter()
            .map(|&i| (state[i].dims(), state[i].dtype()))
            .collect();
        Some(Self { lies, page, mark })
    }

    /// The first `chunks` chunks of every row a position, copied from the cache of `from` to that of `to`,
    /// both as this one.
    pub(crate) fn copy_prefix(
        &self,
        from: &SharedStateTraces<Key>,
        to: &SharedStateTraces<Key>,
        chunks: usize,
    ) -> Result<(), GenerateError> {
        for l in &self.lies {
            for at in (0..l.heads).map(|h| h * l.rows) {
                let rows = chunks * l.chunk;
                from.copy_state_rows(l.i, at, &to.state()[l.i], at, rows, true)?;
            }
        }
        Ok(())
    }

    /// GDDR bytes of a page and of a mark, whole tiles.
    pub(crate) fn bytes(&self) -> [usize; 2] {
        [&self.page, &self.mark].map(|of| {
            of.iter()
                .map(|([a, b, r, c], dtype)| {
                    let rows = (a * b * r).next_multiple_of(32);
                    rows * c.next_multiple_of(32) * dtype.size()
                })
                .sum()
        })
    }

    /// `pages` pages and `marks` marks on `device`, there once this returns: a request does not wait for
    /// them, and a card without room for them says so now.
    pub(crate) fn make<B: TracedBackend>(
        self,
        [pages, marks]: [usize; 2],
        device: &TtDevice,
    ) -> Result<Pages, GenerateError> {
        // One of each shape is uploaded and the rest made from it on the card: nothing of them is held on
        // the host, where `zeros` leaves its values.
        let made = |of: &[([usize; 4], burn::tensor::DType)], n: usize| {
            let mut all: Vec<Vec<TtTensor>> = (0..n).map(|_| Vec::new()).collect();
            for &(d, t) in of {
                let zeros = burn::tensor::Tensor::<B, 4>::zeros(d, (device, t));
                for one in &mut all {
                    one.push(float_input(&(zeros.clone() + zeros.clone())));
                }
            }
            all
        };
        let made = Pages {
            pages: made(&self.page, pages),
            marks: made(&self.mark, marks),
            lies: self.lies,
        };
        B::sync(device).map_err(|e| GenerateError::Refused(e.to_string()))?;
        Ok(made)
    }
}

impl Pages {
    fn copy(
        &self,
        set: &SharedStateTraces<Key>,
        chunk: usize,
        page: usize,
        out: bool,
    ) -> Result<(), GenerateError> {
        for (l, t) in self.lies.iter().zip(&self.pages[page]) {
            for h in 0..l.heads {
                let at = h * l.rows + chunk * l.chunk;
                set.copy_state_rows(l.i, at, t, h * l.chunk, l.chunk, out)?;
            }
        }
        Ok(())
    }
}

/// Pages and marks for a cache of each of `shapes` in `bytes` of its card's GDDR: a mark for every eight
/// pages, four at least. `None` where a cache has no pages, or there is room for fewer than `least`.
pub(crate) fn room(shapes: &[Option<PageShapes>], bytes: u64, least: usize) -> Option<[usize; 2]> {
    let mut room = usize::MAX;
    for s in shapes {
        let [page, mark] = s.as_ref()?.bytes();
        let left = (bytes as usize).saturating_sub(4 * mark);
        room = room.min(left / (8 * page + mark).max(1));
    }
    let pages = 8 * room;
    (pages >= least.max(1)).then_some([pages, room.max(4)])
}

/// Past sequences' pages of one cache, or of each of a pipeline's two.
pub(crate) struct Saved {
    store: PrefixStore,
    caches: Vec<Pages>,
}

/// A cache a store is of: its set and what it can be gone on from.
pub(crate) type Of<'a> = (&'a SharedStateTraces<Key>, &'a mut Kept);

impl Saved {
    pub(crate) fn new(chunk: usize, caches: Vec<Pages>) -> Self {
        let sizes = |p: &Pages| (p.pages.len(), p.marks.len());
        let (pages, marks) = sizes(&caches[0]);
        assert!(caches.iter().all(|c| sizes(c) == (pages, marks)));
        let marks = match caches.iter().all(|c| c.marks.iter().all(Vec::is_empty)) {
            true => 0,
            false => marks,
        };
        Self {
            store: PrefixStore::new(chunk, pages, marks),
            caches,
        }
    }

    /// The furthest position `prompt` can go on from ([`PrefixStore::furthest`]).
    pub(crate) fn furthest(&self, prompt: &[i32], common: usize) -> usize {
        self.store.furthest(prompt, common)
    }

    /// Keep the sequence `whole`, which `of` hold, as far as its last boundary that can be gone on from.
    /// A copy that fails leaves the store empty and is said on stderr: the sequence itself is unharmed.
    pub(crate) fn save(&mut self, whole: &[i32], of: &mut [Of<'_>]) {
        // The boundaries every cache has the running state of.
        let mut at = of[0].1.boundaries();
        at.retain(|&p| p <= whole.len() && of.iter().all(|(_, k)| k.boundaries().contains(&p)));
        let chunk = self.store.chunk();
        let save = self.store.save(&whole[..whole.len() / chunk * chunk], &at);
        if let Err(e) = self.copy_out(&save, of) {
            self.store.clear();
            eprintln!("earlier prompts are no longer kept: {e}");
        }
    }

    fn copy_out(&self, save: &Save, of: &mut [Of<'_>]) -> Result<(), GenerateError> {
        for (cache, (set, kept)) in self.caches.iter().zip(of) {
            for &(chunk, page) in &save.pages {
                cache.copy(set, chunk, page, true)?;
            }
            for &(position, mark) in &save.marks {
                kept.give(position, &cache.marks[mark])?;
            }
        }
        Ok(())
    }

    /// Give `of` back what is kept of `prompt`, its first `live` tokens theirs already: they can go on
    /// from the position returned. On an error nothing says what they hold.
    pub(crate) fn load(
        &mut self,
        prompt: &[i32],
        common: usize,
        live: usize,
        of: &mut [Of<'_>],
    ) -> Result<usize, GenerateError> {
        let Some(Found { at, pages, mark }) = self.store.find(prompt, common) else {
            return Ok(0);
        };
        for (cache, (set, kept)) in self.caches.iter().zip(of) {
            for (chunk, &page) in pages.iter().enumerate().skip(live / self.store.chunk()) {
                cache.copy(set, chunk, page, false)?;
            }
            if let Some(mark) = mark {
                kept.take(at, &cache.marks[mark])?;
            }
        }
        Ok(at)
    }
}
