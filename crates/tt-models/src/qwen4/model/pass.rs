//! The layers' pass over a [`Qwen4Cache`] ([`Qwen4::layers_pass`]): what its layers share
//! ([`Pass`]), a mixer's part of it, and the state it leaves ([`Made`]).

use burn::tensor::backend::Backend;
use burn::tensor::{IndexingUpdateOp, Int, Tensor};
use burn_tt::profile::section;

use super::super::hyper::write;
use super::super::qsa::QsaIndexer;
use super::cache::{Passed, Qwen4Cache};
use super::Qwen4;
use crate::chosen_keys::ChosenKeys;
use crate::generate::FixedShapeCache;
use crate::kv_cache::{CacheLayout, FixedWrite};
use crate::pipeline::Enter;
use crate::qwen35::{At, FixedAt, GatedAttention, GatedDeltaNet, Reads};
use crate::rope::Rope;
use crate::short_conv::After;

/// What the layers of one pass share.
struct Pass<'a, B: Backend> {
    model: &'a Qwen4<B>,
    cache: &'a Qwen4Cache<B>,
    dev: B::Device,
    /// The tokens, and the cache's first positions they attend to.
    t: usize,
    len: usize,
    /// The tokens may yet be refused: the recurrent states stay and the updates are kept apart.
    holds: bool,
    /// Of an attention layer, its keys and values alone.
    keys_only: bool,
    at: FixedAt<B>,
    /// The attention layers' keys and values, and the DeltaNets' states, two tensors a layer.
    kv: Vec<Tensor<B, 4>>,
    recurrent: Vec<Tensor<B, 4>>,
    index: Option<Index<B>>,
}

/// The indexers' part of a pass over a cache that keeps their keys.
struct Index<B: Backend> {
    write: FixedWrite<B>,
    /// The cache's keys, one tensor an attention layer and, of an odd count of them, a spare.
    keys: Vec<Tensor<B, 4>>,
    /// Of a pass that attends past the dense range.
    groups: Option<Groups<B>>,
    /// Of such a pass that has queries.
    queries: Option<Queries<B>>,
}

/// The groups a pass touches. The pass that writes a group's last row writes its key: of rows
/// `s .. s + t`, at most `ceil(t / c)` groups from `s / c` on, whatever the alignment, all below the
/// cache's end. One that is touched but not completed is rewritten by the pass that completes it. Only
/// a pass past the dense range writes them: within it they would cost every step (1% of a short one)
/// and nothing reads them, so a generator catches the cache up before the first selecting pass after a
/// dense one ([`crate::generate::FixedShapeDecoder::caught_up`]).
struct Groups<B: Backend> {
    /// The groups, `[touched, 1]`.
    at: Tensor<B, 2, Int>,
    /// Their raw keys' rows, `[touched c]`.
    rows: Tensor<B, 1, Int>,
    /// Their first rows' rotary rows.
    rope: Rope<B>,
}

/// What the queries of a selecting pass choose from.
struct Queries<B: Backend> {
    /// Each one's visible positions, those its causal mask leaves: its own and every one before it, at
    /// most `len` (a padding row at or past `len` sees them all).
    visible: Tensor<B, 1, Int>,
    /// Where each reads its chosen groups' rows alone; elsewhere the pass reads the cache under a mask.
    chosen: Option<ChosenKeys<B>>,
}

/// The n-gram layer's convolution inputs, and which of a pass's rows they advance past.
struct Ngram<B: Backend> {
    state: Tensor<B, 3>,
    ending: After<B>,
}

/// The new state, as far as the layers have come.
struct Made<B: Backend> {
    kv: Vec<Tensor<B, 4>>,
    recurrent: Vec<Tensor<B, 4>>,
    /// The indexers' keys, then their group keys.
    index: Vec<Tensor<B, 4>>,
    pooled: Vec<Tensor<B, 4>>,
    held: Vec<Tensor<B, 4>>,
}

/// The first position of a pass at `at`.
fn first<B: Backend>(at: &At<B>) -> &Tensor<B, 1, Int> {
    match at {
        At::Step(start) | At::Chunk { start, .. } | At::Held { start } => start,
    }
}

impl<B: Backend> Qwen4<B> {
    /// The layers' pass. With `keys_only` an attention layer's keys and values alone: the state of
    /// the one layer of a guesser that nothing is asked of yet.
    pub(super) fn layers_pass(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        len: usize,
        cache: &Qwen4Cache<B>,
        keys_only: bool,
    ) -> Passed<B> {
        let cfg = &self.config;
        let ([n, t], dev) = match &enter {
            Enter::Tokens(tokens) => (tokens.dims(), tokens.device()),
            Enter::Streams(x) => ([1, x.dims()[0]], x.device()),
        };
        let max_len = cache.max_len();
        assert!(
            n == 1 && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let embed = section::<B>(&dev, "embed");
        let mut x = match enter {
            Enter::Tokens(tokens) => self.embedded(tokens),
            Enter::Streams(x) => x.reshape([1, t, cfg.streams()]),
        };
        drop(embed);
        let positions = section::<B>(&dev, "positions");
        // Without a mask over the cache where no query reads it whole.
        let gathers = keys_only || self.gathers(&at, len, cache, &dev);
        let (at_all, recurrent) = cache.hybrid.fixed_at(&cfg.mixer, &at, t, len, !gathers);
        let mut ngram = Ngram::of(&at, cache);
        let kv = cache
            .hybrid
            .kv()
            .map_or_else(Vec::new, crate::kv_cache::FixedCache::state);
        let index = self.index(&at, t, len, cache, &at_all, [gathers, keys_only]);
        drop(positions);
        let pass = Pass {
            model: self,
            cache,
            dev: dev.clone(),
            t,
            len,
            holds: matches!(at, At::Held { .. }),
            keys_only,
            at: at_all,
            kv,
            recurrent,
            index,
        };
        let mut made = Made::new();
        // The last MoE's output and its weights, not yet added to the streams: the next read adds it.
        let mut pending: Option<[Tensor<B, 3>; 2]> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let Ngram { state, ending } = ngram.as_mut().expect("an n-gram state");
                let rows = rows.clone().expect("the host's n-gram rows");
                let ple_section = section::<B>(&dev, "ple");
                let delta = match pending.take() {
                    Some([y, w]) => {
                        let (x_next, delta) = ple.write_and_forward(x, y, w, rows, state, ending);
                        x = x_next;
                        delta
                    }
                    None => ple.forward(x.clone(), rows, state, ending),
                };
                drop(ple_section);
                x = x + delta;
            }
            // After the n-gram part, which the whole model runs once, whatever its layers.
            let (kind, here, of) = cfg.mixer.layer_kind(self.span.start + i, self.span());
            let _layer = burn_tt::profile::layer::<B>(&dev, kind, here, of);
            let attn_in = section::<B>(&dev, "attn.in");
            let (h, w) = match pending.take() {
                Some([y, w]) => {
                    let (x_next, h, w) = layer.attn_hyper_connection.write_and_read(x, y, w);
                    x = x_next;
                    (h, w)
                }
                None => layer.attn_hyper_connection.read(x.clone()),
            };
            drop(attn_in);
            let y = match (&layer.linear_attn, &layer.self_attn) {
                (Some(net), None) => pass.delta_net(net, h, &mut made),
                (None, Some(attn)) => {
                    match pass.attention(attn, layer.indexer.as_ref(), h, &mut made) {
                        Some(y) => y,
                        None => continue,
                    }
                }
                _ => unreachable!("a layer has one mixer"),
            };
            let mlp_in = section::<B>(&dev, "mlp.in");
            let (x_next, h, w) =
                layer
                    .mlp_hyper_connection
                    .write_and_read(x, y, w.expect("a block's read"));
            x = x_next;
            drop(mlp_in);
            let y = self.moe(i, h);
            pending = Some([y, w.expect("a block's read")]);
        }
        let (out, streams) = match keys_only {
            true => (x.reshape([t, cfg.streams()]), None),
            false => self.left(x, pending, at, t, &dev),
        };
        Passed {
            out,
            streams,
            state: made.state(pass, ngram),
        }
    }

    /// Whether a pass at `at` that attends to the first `len` positions selects and each of its
    /// queries reads its chosen groups' rows alone ([`ChosenKeys`]): a step's always, a chunk's where
    /// the card has that attention as one op. Elsewhere a chunk reads the cache under a mask.
    fn gathers(&self, at: &At<B>, len: usize, cache: &Qwen4Cache<B>, dev: &B::Device) -> bool {
        let (cfg, m) = (&self.config, &self.config.mixer);
        let (c, k) = (
            cfg.indexer_compress,
            cfg.indexer_budget / cfg.indexer_compress,
        );
        let by_row = || {
            let shape = burn_tt::ChosenShape {
                kv: m.kv_heads,
                per: m.heads / m.kv_heads,
                d: m.head_dim,
                ids: ChosenKeys::<B>::rows_of(c, k) / c,
            };
            cache.hybrid.kv().is_some_and(|kv| {
                matches!(kv.layout(), CacheLayout::Blocks { block, .. } if block == c)
                    && burn_tt::attention_chosen_runs::<B>(dev, shape, kv.dtype())
            })
        };
        len > cfg.dense_limit()
            && cache.index_keys.is_some()
            && len % c == 0
            && cache.max_len() % c == 0
            && (matches!(at, At::Step(_)) || by_row())
    }

    /// The indexers' part of a pass of `t` tokens, `None` over a cache without their keys: those are
    /// written by every pass over a long cache, the selection computed only where the pass attends
    /// past the dense range.
    fn index(
        &self,
        at: &At<B>,
        t: usize,
        len: usize,
        cache: &Qwen4Cache<B>,
        at_all: &FixedAt<B>,
        [gathers, keys_only]: [bool; 2],
    ) -> Option<Index<B>> {
        let cfg = &self.config;
        let keys = cache.index_keys.as_ref()?;
        let start = first(at);
        let write = match (at, &at_all.attend) {
            (At::Step(_), _) => keys.step_write_rows(start.clone(), len),
            (_, _) if gathers => keys.chunk_write_rows(start.clone(), t, len).0,
            // The keys' and values' write's causal mask: the same chunk over the same positions, not
            // built again.
            (_, Some(attend)) => keys.chunk_write_sharing(start.clone(), t, len, attend.later()),
            (_, None) => keys.chunk_write_within(start.clone(), t, len).0,
        };
        let keys = keys.state();
        let sparse = len > cfg.dense_limit();
        let c = cfg.indexer_compress;
        let queries = (sparse && !keys_only).then(|| {
            let own = match at {
                At::Step(position) => position.clone(),
                At::Chunk { .. } | At::Held { .. } => {
                    start.clone().expand([t]) + cache.hybrid.positions().clone().narrow(0, 0, t)
                }
            };
            let visible = own.add_scalar(1).clamp_max(len as i64);
            let k = cfg.indexer_budget / c;
            let chosen = gathers.then(|| ChosenKeys::new(visible.clone(), len, c, k));
            Queries { visible, chosen }
        });
        Some(Index {
            write,
            keys,
            groups: sparse.then(|| Groups::of(start.clone(), t.div_ceil(c), c, cache)),
            queries,
        })
    }

    /// What the pass hands on: the logits after the rows `at` asks for and the streams `[t, streams]`
    /// they were read from, or before the model's last layers those streams alone.
    fn left(
        &self,
        x: Tensor<B, 3>,
        pending: Option<[Tensor<B, 3>; 2]>,
        at: At<B>,
        t: usize,
        dev: &B::Device,
    ) -> (Tensor<B, 2>, Option<Tensor<B, 2>>) {
        let (hidden, wide) = (self.config.mixer.hidden, self.config.streams());
        if self.lm_head.is_none() {
            let x = match pending {
                Some([y, w]) => {
                    let _s = section::<B>(dev, "mlp.out");
                    write(x, y, w)
                }
                None => x,
            };
            return (x.reshape([t, wide]), None);
        }
        let last_section = section::<B>(dev, "final");
        let (streams, mixed) = match pending {
            Some([y, w]) => {
                let mixer = self.hyper_connection_mixer.as_ref();
                let mixer = mixer.expect("the last layers' mixer");
                let (left, mixed, _) = mixer.write_and_read(x, y, w);
                (Some(left.reshape([t, wide])), mixed)
            }
            None => (None, self.mixed(x)),
        };
        let row = match at {
            At::Step(_) => mixed.reshape([1, hidden]),
            At::Held { .. } => mixed.reshape([t, hidden]),
            At::Chunk { last, .. } => mixed
                .reshape([t, hidden])
                .select(0, last)
                .reshape([1, hidden]),
        };
        drop(last_section);
        let _head = section::<B>(dev, "head");
        (row.matmul(self.head_weight()), streams)
    }
}

impl<B: Backend> Ngram<B> {
    /// The state a pass at `at` starts from: zeros for a chunk from position 0, and a padded chunk's
    /// ends at its prompt's last token. `None` where the n-gram layer is not here.
    fn of(at: &At<B>, cache: &Qwen4Cache<B>) -> Option<Self> {
        let state = cache.ple.as_ref()?;
        let [_, _, past, width] = state.dims();
        let state = state.clone().reshape([1, past, width]);
        Some(match at {
            At::Step(_) => Self {
                state,
                ending: After::Advanced,
            },
            At::Held { .. } => Self {
                state,
                ending: After::Inputs,
            },
            At::Chunk { start, last, mask } => {
                let fresh = start.clone().equal_elem(0).reshape([1, 1, 1]);
                Self {
                    state: state.mask_fill(fresh.expand([1, past, width]), 0.0),
                    ending: match mask {
                        true => {
                            let positions = cache.hybrid.positions();
                            After::Ending(crate::short_conv::carry(positions, last, past))
                        }
                        false => After::Advanced,
                    },
                }
            }
        })
    }
}

impl<B: Backend> Groups<B> {
    /// The `touched` groups of `c` positions a pass from `start` on touches, made once a pass.
    fn of(start: Tensor<B, 1, Int>, touched: usize, c: usize, cache: &Qwen4Cache<B>) -> Self {
        let device = start.device();
        let at = start.div_scalar(c as i64).expand([touched])
            + Tensor::<B, 1, Int>::arange(0..touched as i64, &device);
        let first = at.clone().mul_scalar(c as i64);
        let rows = (first.clone().reshape([touched, 1]).expand([touched, c])
            + Tensor::<B, 1, Int>::arange(0..c as i64, &device)
                .reshape([1, c])
                .expand([touched, c]))
        .reshape([touched * c]);
        let rope = cache.hybrid.rope().at(first);
        Self {
            at: at.reshape([touched, 1]),
            rows,
            rope,
        }
    }

    /// The cache's group keys `old` with the touched groups' written over them, from a layer's raw
    /// keys `raw`.
    fn written(
        &self,
        model: &Qwen4<B>,
        indexer: &QsaIndexer<B>,
        raw: Tensor<B, 4>,
        old: Tensor<B, 4>,
    ) -> Tensor<B, 4> {
        let (cfg, d) = (&model.config, model.config.indexer_dim);
        let ([touched, _], [rows]) = (self.at.dims(), self.rows.dims());
        let max_len = raw.dims()[2];
        let raw = raw
            .reshape([max_len, d])
            .select(0, self.rows.clone())
            .reshape([1, 1, rows, d]);
        let fresh = indexer.pool(cfg, raw, &self.rope).reshape([touched, 1, d]);
        let [_, _, slots, _] = old.dims();
        old.reshape([slots, 1, d])
            .scatter_nd(self.at.clone(), fresh, IndexingUpdateOp::Assign)
            .reshape([1, 1, slots, d])
    }
}

impl<B: Backend> Pass<'_, B> {
    /// The next DeltaNet's output for `h`.
    fn delta_net(
        &self,
        net: &GatedDeltaNet<B>,
        h: Tensor<B, 3>,
        made: &mut Made<B>,
    ) -> Tensor<B, 3> {
        let (m, blocks) = (&self.model.config.mixer, self.model.delta_blocks);
        let at = made.recurrent.len();
        let [inputs, mut s] = [at, at + 1].map(|i| self.recurrent[i].clone());
        let [_, _, past, c] = inputs.dims();
        let mut conv = inputs.clone().reshape([1, past, c]);
        if self.holds {
            let (y, held) = net.forward_held(m, h, &conv, &s, blocks);
            made.recurrent.extend([inputs, s]);
            made.held.push(held.unsqueeze_dim::<4>(1));
            return y;
        }
        let y = net.forward(m, h, &mut conv, &mut s, self.at.padding.as_ref(), blocks);
        made.recurrent.extend([conv.reshape([1, 1, past, c]), s]);
        y
    }

    /// The next attention layer's output for `h`, `None` of a pass that makes its keys and values
    /// alone.
    fn attention(
        &self,
        attn: &GatedAttention<B>,
        indexer: Option<&QsaIndexer<B>>,
        h: Tensor<B, 3>,
        made: &mut Made<B>,
    ) -> Option<Tensor<B, 3>> {
        let m = &self.model.config.mixer;
        let index_section = section::<B>(&self.dev, "attn.index");
        let at = made.kv.len();
        let cached = [at, at + 1].map(|i| self.kv[i].clone());
        let selected = match (indexer, &self.index) {
            (Some(indexer), Some(index)) => self.selected(indexer, index, h.clone(), made),
            _ => None,
        };
        if self.keys_only {
            drop(index_section);
            made.kv.extend(attn.keys_fixed(m, h, cached, &self.at));
            return None;
        }
        let reads = selected.unwrap_or_else(|| Reads::Prefix(self.at.write().later()));
        drop(index_section);
        let _s = section::<B>(&self.dev, "attn.core");
        let (y, new) = attn.forward_fixed(m, h, cached, &self.at, reads, true);
        made.kv.extend(new);
        Some(y)
    }

    /// Writes a layer's indexer keys for `h`, the attention's input, and its touched groups'. What its
    /// queries read, `None` where they do not select.
    fn selected<'a>(
        &self,
        indexer: &QsaIndexer<B>,
        index: &'a Index<B>,
        h: Tensor<B, 3>,
        made: &mut Made<B>,
    ) -> Option<Reads<'a, B>> {
        let (cfg, t, len) = (&self.model.config, self.t, self.len);
        let (new, q) = indexer.project(cfg, h, &self.at.rope, index.queries.is_some());
        let layer = made.index.len();
        let new = index.write.write(index.keys[layer].clone(), new);
        let old = self.cache.pooled[layer].clone();
        let pooled = match &index.groups {
            Some(groups) => groups.written(self.model, indexer, new.clone(), old),
            None => old,
        };
        made.pooled.push(pooled.clone());
        made.index.push(new);
        let (q, queries) = (q?, index.queries.as_ref()?);
        let groups = len / cfg.indexer_compress;
        let grouped = pooled.slice([0..1, 0..1, 0..groups, 0..cfg.indexer_dim]);
        Some(match &queries.chosen {
            Some(chosen) => Reads::Chosen(chosen, chosen.choose(indexer.scores(q, grouped))),
            None => {
                let skip = indexer.unselected(cfg, q, grouped, len, queries.visible.clone());
                Reads::Prefix(
                    self.at
                        .write()
                        .later()
                        .bool_or(skip.reshape([1, 1, t, len])),
                )
            }
        })
    }
}

impl<B: Backend> Made<B> {
    fn new() -> Self {
        Self {
            kv: Vec::new(),
            recurrent: Vec::new(),
            index: Vec::new(),
            pooled: Vec::new(),
            held: Vec::new(),
        }
    }

    /// All of it in the cache's order ([`Qwen4Cache::own_state`]).
    fn state(mut self, pass: Pass<'_, B>, ngram: Option<Ngram<B>>) -> Vec<Tensor<B, 4>> {
        let cache = pass.cache;
        let mut state = self.kv;
        state.extend(self.recurrent);
        if let Some(index) = pass.index {
            state.extend(self.index);
            // A spare layer is carried as it is.
            state.extend(index.keys.into_iter().skip(cache.index_layers));
            state.extend(self.pooled);
        }
        if let Some(Ngram { state: new, .. }) = ngram {
            let new = new.unsqueeze_dim::<4>(1);
            match (&cache.ple, pass.holds) {
                (Some(old), true) => {
                    state.push(old.clone());
                    self.held.push(new);
                }
                _ => state.push(new),
            }
        }
        state.extend(match pass.holds {
            true => self.held,
            false => cache.held.clone(),
        });
        state
    }
}
