//! What a mesh of cards does not do, it refuses.
//!
//! A `MeshEngine` keeps its tensors on its first card, beside a whole session that could run any op
//! a card has. An op it does not deal over its cards must be refused, not run there: these are the
//! 61 methods of `burn_tt::Engine` that only a card's engine has, each called on a mesh of one
//! dummy card. A call that reached the first card would fail as `Device` (no buffer 0), or succeed.

use burn_tt::engine::*;
use burn_tt::{
    AttentionOperands, BlockArg, BoundedAttention, BufferId, DeltaJobs, Elem, ElementwiseMode,
    EngineTrace, Fidelity, Float, HalfCast, MatmulMode, MeshEngine, OnlineAttention,
    PartialsAttention, PartialsOperands, Rounding, RowsAttention, SrcRoute, TtError, Update,
};
use tt_dummy::{fixture::DEV_FIXTURE, DummyTransport, Fixture};
use tt_isa::eth::Ethernet;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::attention::Placement;
use tt_kernels::kind;
use tt_kernels::link::Link;
use tt_kernels::mesh_trace::MeshTraceError;
use tt_kernels::session::BatchedLayout;
use tt_kernels::shard::{Chip, Fabric, ShardError};
use tt_kernels::tensor::{Eltwise, Product, TensorError};
use tt_tests::harness::{relay_tile, tensix_tile};

/// A buffer nothing holds.
const NONE: BufferId = BufferId::NONE;
const OPERANDS: AttentionOperands = AttentionOperands {
    q: NONE,
    k: NONE,
    v: NONE,
    mask: NONE,
};

/// A trace nothing holds.
const NO_TRACE: EngineTrace = EngineTrace::NONE;

fn mesh() -> MeshEngine<DummyTransport> {
    let fixture = Fixture::parse(DEV_FIXTURE, None).expect("the dummy's fixture");
    let card = tt_dummy::open_device(&fixture, 0).expect("dummy card 0");
    let chip = Chip::new(card, tensix_tile(), relay_tile()).expect("a chip");
    let fabric = Fabric::new(
        vec![chip],
        &[],
        tt_firmware_images::ROLES,
        tt_firmware_images::ETH_E1,
    )
    .expect("a fabric of one card");
    MeshEngine::new(fabric, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 4_000_000)
        .expect("a mesh of one card")
}

type Call = fn(&mut dyn Engine) -> Result<(), TtError>;

macro_rules! calls {
    ($($method:ident($($arg:expr),*);)+) => {
        [$((stringify!($method), (|e| e.$method($($arg),*).map(drop)) as Call)),+]
    };
}

#[test]
fn a_mesh_refuses_what_only_a_card_does() {
    let mut mesh = mesh();
    let refused = calls! {
        cast_bfp(NONE, None);
        cast_bf16_storage(NONE, HalfCast::Narrow);
        matmul_dram_at(NONE.into(), NONE.into(), Fidelity::Lo);
        matmul_dram_batched_at(NONE, NONE, &[], [32, 32, 32], Fidelity::Lo);
        matmul_dram_batched_layout(
            NONE, NONE, &[], [32, 32, 32], BatchedLayout { lhs_padded: false, stacked: true }
        );
        delta_rule([NONE; 6], Update::Fresh, &DeltaJobs { items: vec![], out: [32, 32], dims: [32, 32] });
        delta_blocks([NONE; 8], Update::Fresh, &DeltaJobs { items: vec![], out: [32, 32], dims: [32, 32] });
        delta_blocks_raw([NONE; 6], Update::Fresh, [32; 4]);
        attention_rows(OPERANDS, None, &RowsAttention {
            items: vec![],
            place: Placement { q_step: [0, 0], o_step: [0, 0], out: [32, 32] },
            dims: [32; 4],
            scale: 1.0,
        });
        attention_online(OPERANDS, &OnlineAttention { chains: vec![], dims: [32; 3], rows: 32, scale: 1.0 });
        attention_bounded(NONE, &[], &BoundedAttention {
            chains: vec![], dims: [32; 3], out: [32, 32], scale: 1.0
        });
        attention_partials(
            PartialsOperands { of: OPERANDS, bias: NONE, index: None },
            &PartialsAttention {
                items: vec![], dims: [32; 4], heads: [32, 32], rows: 32, scale: 1.0
            }
        );
        clear_unprotected_programs();
        set_spread_capture(true);
        trace_ops(NO_TRACE);
        trace_record_id(NO_TRACE);
        trace_footprint(NO_TRACE);
        snapshot_state();
        take_snapshot(&[]);
        put_snapshot(&[], &[], &[]);
        copy_into(NONE, NONE);
        copy_all_into(&[(NONE, NONE)]);
        rows_to_host(&[]);
        rows_from_host(&[], &[]);
        set_profile_buffer(None);
        profile_generic_trace(NO_TRACE, &[], &[]);
        set_residency(0);
        probe_captures();
        probe_nc_waits();
        probe_restored_bytes();
        probe_program_log(true);
        gddr_free_bytes();
        host_stage_times();
        set_count_trace_bytes(true);
        set_capture_reuse(true);
        set_l1_region(0);
    };
    for (method, call) in refused {
        let got = call(&mut mesh);
        assert!(
            matches!(got, Err(TtError::Unsupported { .. })),
            "`{method}` on a mesh: {got:?}"
        );
    }
    let profile = mesh.profile_mode(None);
    assert!(
        matches!(&profile, Err(TtError::Device(why)) if why.contains("no profile mode")),
        "`profile_mode` on a mesh"
    );
}

/// The rest of the 61 answer that there is nothing, or are composed of the mesh's own ops.
#[test]
fn a_mesh_answers_the_rest_without_its_first_card() {
    let mut mesh = mesh();
    let e: &mut dyn Engine = &mut mesh;
    e.claim_thread();
    e.usable().expect("a mesh reports no broken card");
    assert_eq!(e.elementwise_mode(), ElementwiseMode::Sfpu);
    assert_eq!(e.matmul_mode(), MatmulMode::Fast);
    assert!(e.mesh_group().is_none() && !e.supports_batched_layout());
    e.place_split(NONE, 1, &[(0, 0)])
        .expect("a weight stays whole");

    // Plans, program placement and names are the first card's session's: none is kept or asked.
    assert!(!e.begin_trace_planned(1).expect("no plan"));
    e.keep_plan_as(1, "a trace").expect("no plan to keep");
    assert!(!e.begin_trace_cached(1).expect("no cached plan"));
    assert!(!e.has_pending_plan().expect("no pending plan"));
    assert!(!e.clear_scattered_programs().expect("nothing to clear"));
    assert!(!e.capture_failed());
    e.set_scratch_sharing(true);
    e.keep_past_capture(true);
    e.set_op_label("op");
    e.set_op_section("section");
    e.set_trace_name(NO_TRACE, "a trace".into());
    assert!(e.profile_report().expect("no profile").is_none());

    let a = e.upload(&[1.0; 32 * 32], 32, 32).expect("a matrix");
    let block = BlockArg {
        id: a,
        at: [0, 0],
        dims: [32, 32],
    };
    let double = Eltwise {
        kind: kind::MUL_SCALAR,
        scalar: 2.0,
        scalar2: 0.0,
    };
    for (out, round) in [(Float::F32, Rounding::None), (Float::Bf16, Rounding::Bf16)] {
        let made = [
            e.rms_norm_as(a, None, 1e-6, out),
            e.eltwise_op_as(double, a, None, None, round),
            e.eltwise_blocks_as(double, block, None, None, round),
        ];
        for made in made {
            let (made, dims) = made.expect("composed of the op and a cast");
            assert_eq!(dims, [32, 32]);
            e.free(made);
        }
    }
    // The products go over the fabric, which counts them.
    let products = |e: &mut dyn Engine| {
        let done = e.mesh_execution().expect("a mesh counts its products");
        done.completed_matmuls.iter().sum::<u64>()
    };
    let before = products(e);
    for out in [Elem::F32, Elem::BF16] {
        let (made, _) = e
            .matmul_dram_as(a.into(), a.into(), out.into())
            .expect("the mesh's product, then a cast");
        e.free(made);
    }
    assert_eq!(products(e), before + 2);

    e.begin_trace_planning().expect("the mesh's own capture");
    let refused = e.begin_trace().expect_err("one capture at a time");
    assert!(!matches!(refused, TtError::Unsupported { .. }), "{refused}");
}

/// A fabric of one dummy card that computes on `compute`, joined by `links`.
fn fabric(
    compute: NocCoord<Noc0>,
    links: &[(usize, usize, Link)],
) -> Result<Fabric<DummyTransport>, ShardError> {
    let fixture = Fixture::parse(DEV_FIXTURE, None).expect("the dummy's fixture");
    let card = tt_dummy::open_device(&fixture, 0).expect("dummy card 0");
    let chip = Chip::new(card, compute, relay_tile()).expect("a chip");
    let (roles, e1) = (tt_firmware_images::ROLES, tt_firmware_images::ETH_E1);
    Fabric::new(vec![chip], links, roles, e1)
}

/// A chip whose session does not open keeps its device and has no session: a trace of the fabric is
/// refused, and another try opens it no more than the first.
#[test]
fn a_fabric_whose_session_did_not_open_keeps_its_device() {
    // An Ethernet tile: a session computes on none.
    let no_tensix = NocCoord::new(1, 1).expect("a coordinate");
    let mut fabric = fabric(no_tensix, &[]).expect("a fabric of one card");
    let (_, b, _) = tt_firmware_images::DM_B;
    let (_, nc, _) = tt_firmware_images::DM_NC;
    for _ in 0..2 {
        let failed = fabric.enable_resident(b, nc);
        assert!(matches!(failed, Err(ShardError::Shape(_))), "{failed:?}");
    }
    let grid = tt_kernels::session::tensix_grid(fabric.chips[0].device());
    assert!(grid.is_ok(), "{grid:?}");
    let trace = fabric.begin_mesh_trace();
    assert!(
        matches!(trace, Err(MeshTraceError::NoSession(0))),
        "{trace:?}"
    );
}

/// A fabric refuses links that join no two of its chips, and operands that are not their shape.
#[test]
fn a_fabric_refuses_what_does_not_fit_it() {
    let tile = |x| Ethernet::FULL.tile(x).expect("an Ethernet tile");
    let link = Link {
        a: tile(1),
        b: tile(2),
    };
    for (p, q) in [(0, 0), (0, 1), (7, 0)] {
        let joined = fabric(tensix_tile(), &[(p, q, link)]).map(drop);
        assert!(
            matches!(joined, Err(ShardError::Shape(_))),
            "{p}-{q}: {joined:?}"
        );
    }
    let mut fabric = fabric(tensix_tile(), &[]).expect("a fabric of one card");
    fabric
        .enable_resident(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .expect("a session on the dummy card");
    let session = fabric.chips[0].session();
    let a = session.upload(&[1.0; 6], 2, 3).expect("a tensor");
    let b = session.upload(&[1.0; 4], 2, 2).expect("a tensor");
    let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let product = fabric.matmul_resident(Product::new(&a, &b, how), 1);
    assert!(matches!(product, Err(TensorError::Shape(_))), "{product:?}");
}
