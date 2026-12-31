//! Measured choices: where they come from, who measures them, and how they are kept on disk.

use std::sync::mpsc;
use std::time::Duration;

use tt_isa::format::TileFormat;

use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::matmul_dram::block_stream::{block_stream_choice, product_question};
use crate::tensor::matmul_dram::choices_file::{
    block_line, decode_choice, decode_reuse, decode_thin, decode_times, encode_choice,
    encode_reuse, encode_thin, encode_times, thin_line, ChoicesFile, Damaged,
};
use crate::tensor::matmul_dram::measured::{
    ask, block_source, choices, measured_choice, note_measured, note_measurement, BlockChoice,
    BlockSource, Measured, Question,
};
use crate::tensor::matmul_dram::reads::{BlockStream, Reuse};
use crate::tensor::matmul_dram::thin::{ThinChoice, ThinQuestion};

/// A choice kept without times is the planner's first pick, not a measurement's: what a session
/// keeps when measuring is off. **Control:** with times it is measured, and one that came from
/// the choices' file says so.
#[test]
fn a_choice_nothing_timed_is_the_planners() {
    let question = |nt: usize| {
        product_question(
            [256, 8192, nt * 32],
            [false, false],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            8,
            true,
        )
        .unwrap()
        .expect("several rows and K tiles")
    };
    let choice = Some(BlockChoice {
        block: [1, 4, 1],
        reuse: Reuse::Off,
    });
    // Questions no other test asks: the measurements are the process's.
    let (untimed, timed, filed) = (question(1237), question(1239), question(1241));
    assert_eq!(block_source(&untimed), BlockSource::Unmeasured);
    note_measured(untimed, choice, None);
    assert_eq!(measured_choice(&untimed).choice(), choice);
    assert_eq!(block_source(&untimed), BlockSource::Unmeasured);
    note_measured(timed, choice, Some([2.0, 1.0]));
    assert_eq!(block_source(&timed), BlockSource::Measured);
    note_measured(filed, choice, Some([2.0, 1.0]));
    choices().from_file.insert(Question::Block(filed));
    assert_eq!(block_source(&filed), BlockSource::File);
}

/// A measurement that failed leaves the planner's pick, and it is not called measured.
/// **Control:** one that succeeded is.
#[test]
fn a_failed_measurement_measured_nothing() {
    let question = |nt: usize| {
        product_question(
            [256, 8192, nt * 32],
            [false, false],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            8,
            true,
        )
        .unwrap()
        .expect("several rows and K tiles")
    };
    let pick = |kq| BlockChoice {
        block: [1, kq, 1],
        reuse: Reuse::Off,
    };
    let (failed, timed) = (question(1243), question(1245));
    note_measurement(failed, pick(4), Err("a tile was reset"));
    assert_eq!(measured_choice(&failed), Measured::Choice(pick(4)));
    assert_eq!(block_source(&failed), BlockSource::Unmeasured);
    note_measurement::<String>(timed, pick(4), Ok((pick(8), [2.0, 1.0])));
    assert_eq!(measured_choice(&timed), Measured::Choice(pick(8)));
    assert_eq!(block_source(&timed), BlockSource::Measured);
}

/// A second thread that asks what a first is measuring waits for it; another question does not.
#[test]
fn a_second_asker_waits_for_the_first() {
    let question = |m| {
        Question::Thin(ThinQuestion {
            m,
            tiles: [1, 7, 9],
            transposed: [false; 2],
            route: SrcRoute::Tf32FromFp32,
            fidelity: Fidelity::HiFi4,
            units: 3,
        })
    };
    let first = ask(question(2));
    let (said, heard) = mpsc::channel();
    std::thread::scope(|s| {
        for m in [2, 3] {
            let said = said.clone();
            s.spawn(move || {
                let _asking = ask(question(m));
                said.send(m).unwrap();
            });
        }
        assert_eq!(heard.recv().unwrap(), 3);
        assert!(heard.recv_timeout(Duration::from_millis(100)).is_err());
        drop(first);
        assert_eq!(heard.recv().unwrap(), 2);
    });
}

#[test]
fn every_choice_and_time_reads_back_as_written() {
    let reuses = [
        Reuse::Off,
        Reuse::Auto,
        Reuse::Pull {
            holders: 4,
            b_holders: None,
        },
        Reuse::Pull {
            holders: 2,
            b_holders: Some(8),
        },
        Reuse::Multicast { a: true, b: false },
        Reuse::Multicast { a: false, b: true },
        Reuse::Multicast { a: true, b: true },
        Reuse::Multicast { a: false, b: false },
    ];
    for reuse in reuses {
        assert_eq!(decode_reuse(&encode_reuse(reuse)), Some(reuse));
        let c = Some(BlockChoice {
            block: [2, 8, 4],
            reuse,
        });
        assert_eq!(decode_choice(&encode_choice(c)), Ok(c));
    }
    assert_eq!(decode_choice(&encode_choice(None)), Ok(None));
    for t in [None, Some([12.5, 9.75]), Some([f64::NAN, 1e-3])] {
        let back = decode_times(&encode_times(t)).unwrap();
        assert_eq!(
            back.map(|[a, b]| [a.to_bits(), b.to_bits()]),
            t.map(|[a, b]| [a.to_bits(), b.to_bits()])
        );
    }
    for c in [
        None,
        Some(ThinChoice::Pull(3)),
        Some(ThinChoice::Block([1, 4, 2])),
        Some(ThinChoice::PulledBlock([1, 52, 7], 16)),
    ] {
        assert_eq!(decode_thin(&encode_thin(c)), Ok(c));
    }
}

/// The file's text is what other builds and other processes read: these lines are its form, and a
/// file of them opens to the choices they say. **Control:** a damaged line is skipped, not counted.
#[test]
fn a_choices_file_reads_back_the_lines_it_is_made_of() {
    let (route, fidelity) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let thin = ThinQuestion {
        m: 32,
        tiles: [1, 64, 208],
        transposed: [false, true],
        route,
        fidelity,
        units: 96,
    };
    let asked = format!("{thin:?}");
    assert_eq!(
        asked,
        "ThinQuestion { m: 32, tiles: [1, 64, 208], transposed: [false, true], \
         route: Tf32FromFp32, fidelity: HiFi4, units: 96 }"
    );
    let pulled = Some(ThinChoice::PulledBlock([1, 52, 7], 16));
    let block = BlockChoice {
        block: [2, 8, 4],
        reuse: Reuse::Pull {
            holders: 1,
            b_holders: None,
        },
    };
    let answer = (Some(block), Some([12.5, 9.0]));
    let lines = [thin_line(&asked, pulled), block_line("a block's", answer)];
    assert_eq!(lines[0], format!("T\t{asked}\tpulled-block:16:1,52,7"));
    assert_eq!(lines[1], "B\ta block's\t2,8,4;pull:1\t12.5,9.0");

    let name = format!("tt-choices-{}", std::process::id());
    let path = std::env::temp_dir().join(name).join("choices.tsv");
    let mut file = ChoicesFile::open(path.clone());
    for line in [&lines[0], "T\tanother\tpull:", &lines[1]] {
        file.append(line).unwrap();
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let read = ChoicesFile::open(path.clone());
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    assert_eq!(
        text,
        format!("{}\nT\tanother\tpull:\n{}\n", lines[0], lines[1])
    );
    assert_eq!(read.thin, [(asked, pulled)].into());
    assert_eq!(read.blocks, [("a block's".to_string(), answer)].into());
}

#[test]
fn a_damaged_entry_does_not_parse() {
    for bad in [
        "",
        "1,2;off",
        "1,2,3",
        "1,2,3;",
        "1,2,3;pull:",
        "1,2,3;mcast:c",
        "x,2,3;off",
    ] {
        assert_eq!(decode_choice(bad), Err(Damaged), "{bad:?}");
    }
    for bad in ["", "1", "a,b"] {
        assert_eq!(decode_times(bad), Err(Damaged), "{bad:?}");
    }
    for bad in ["", "pull:", "block:1,2", "other"] {
        assert_eq!(decode_thin(bad), Err(Damaged), "{bad:?}");
    }
}

/// A chunk of `K` so long that a row of `A` is wider than its address: Muse Glimmer's `o`.
#[test]
fn a_block_of_a_long_chunk_fits() {
    let route = SrcRoute::edges(TileFormat::BF16, TileFormat::BFP8).unwrap();
    let block = BlockStream::Fixed([1, 64, 4]);
    let tiles = [1, 64, 208];
    let shape = block_stream_choice(block, tiles, 96, f64::INFINITY, route, Fidelity::HiFi2);
    assert!(shape.is_some_and(|s| s.tiles[1] > 60), "{shape:?}");
}
