# Blackhole instruction layouts MEASURED on ttsim or silicon, where the pinned
# specification draws only Wormhole's.
#
# Same dialect as `Diagrams/Src/Bits32.py`, read by the same parser and never run, so an
# entry here is held to the same grammar and structural checks as the specification's
# own. It is not part of the specification and is not covered by its digest.
#
# Every entry is `<KEY>_BH`, supersedes the Wormhole diagram `<KEY>`, and has a
# row in `measured.rs` naming:
#   * the fields whose position was measured to differ from Wormhole's, and
#   * the gate that measured them.
# Every other field is carried over from the Wormhole diagram unchanged -- and
# `gen-isa` refuses the entry if one is not -- so carried fields remain exactly as
# unverified as they were. `gen-isa` also refuses an entry once the specification
# draws the instruction for Blackhole itself: the measurement then moves to
# `measured::CORROBORATED`, which holds the drawing to it.
#
# `UNPACR_NOP`'s page gives Blackhole's layout in words and draws none; `gen-isa`
# holds these two to the words.

DIAGRAMS = {
    "UNPACR_NOP_SETDVALID_BH": diagram(
        (0, 9, "0x1e9"),
        (23, 1, "WhichUnpacker"),
        (24, 8, "0x43"),
    ),
    "UNPACR_NOP_ZEROSRC_BH": diagram(
        (0, 2, "1"),
        (2, 2, "NegativeInfSrcA"),
        (4, 1, "BothBanks"),
        (5, 1, "WaitLikeUnpacr"),
        (6, 1, "0"),
        (23, 1, "WhichUnpacker"),
        (24, 8, "0x43"),
    ),
}
