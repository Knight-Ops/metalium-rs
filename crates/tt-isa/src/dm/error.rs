//! Why a mover refused a descriptor, an entry or a record, or stopped: the code in
//! [`super::ERROR`] or [`super::QUEUE_ERROR`].

/// No error.
pub const NONE: u32 = 0;

// Word 12 is retired, never to be reused: cards and logs of older images hold it as the code of a
// host-encoded read that failed its checksum.
crate::codes::word_codes! {
    /// A mover's refusal, or what stopped it. The host's checks give the same refusals before
    /// anything is sent.
    pub struct MoverError;

    /// An op that is neither read nor write, or an entry with a word its op does not define.
    OP = 1;
    /// A channel the chip does not report usable, or a range past its extent.
    RANGE = 2;
    /// A port beyond the channel's three.
    PORT = 3;
    /// DRAM and L1 addresses not congruent mod 64 (read, `dram::ALIGN`) or 16
    /// (write), or an L1 range outside L1.
    ALIGNMENT = 4;
    /// Zero bytes.
    LENGTH = 5;
    /// A role panicked while running an [`op::KERNEL`](super::op::KERNEL) entry.
    ROLE = 6;
    /// A [`op::KERNEL`](super::op::KERNEL) entry with generation zero.
    GENERATION = 7;
    /// A [`op::KERNEL`](super::op::KERNEL) entry naming a program outside the program
    /// cache, misaligned, or longer than a program may be.
    PROGRAM = 8;
    /// The tile's other mover has stopped on an error or panicked, or is not
    /// idle when a packet needs it.
    PEER = 9;
    /// An entry or record the mover's direction does not run: a GDDR write on
    /// RISCV B, which only reads (`Mover::permits`).
    DIRECTION = 10;
    /// A native operation rejected a logical input: a division by zero, or an index outside
    /// its table (an indexed copy's or a row lookup's).
    DOMAIN = 11;
    /// A tensor reference in a layout its record does not read: a weight laid by column
    /// ([`RefMarks::BY_COLUMN`](super::record::RefMarks::BY_COLUMN)) anywhere but a
    /// [`GATHER`](super::record::GATHER), or a reader's L1 order by column
    /// ([`RefMarks::L1_BY_COLUMN`](super::record::RefMarks::L1_BY_COLUMN)) on what cannot take it.
    LAYOUT = 13;
    /// A wait for the mover's own multicasts' write acknowledgements (NC's run of
    /// [`op::WRITE_L1_MCAST`](super::op::WRITE_L1_MCAST)s, B's last barrier release) cancelled
    /// through the streams' abort word before they all arrived: `super::ACK_WAIT` names what it
    /// waited for.
    ACKS = 14;
    /// A credit wait cancelled by an E1 that took a record or acknowledgement out of sequence
    /// ([`ABORT_TILE`](crate::eth::mover::ABORT_TILE)): the abort word's code is the error.
    E1_ANOMALY_ABORT = crate::eth::mover::ANOMALY_ABORT;
}

impl core::error::Error for MoverError {}

/// An error word's name, for reports ([`MoverError::name`]).
pub const fn name(word: u32) -> &'static str {
    MoverError::from_word(word).name()
}
