//! Checked XY and ZW address-counter operations. Blackhole Z/W live counters
//! and cursor anchors are thirteen bits; unpacker input addressing sees only
//! the low eight bits. Counters are private to the issuing Tensix thread. The
//! unsupported cross-thread override is deliberately absent from this API.
use crate::isa::{generated::typed, Bits, Instruction};

/// One or more counter owners. A zero target mask cannot be constructed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Targets(u8);

impl Targets {
    pub const UNPACKER0: Self = Self(1);
    pub const UNPACKER1: Self = Self(2);
    pub const PACKERS: Self = Self(4);
    pub const ALL: Self = Self(7);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn names(self, target: Self) -> Bits<1> {
        Bits::flag(self.0 & target.0 != 0)
    }
}

/// Increments for the input (0) and output/end (1) channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Xy {
    pub x0: Bits<3>,
    pub y0: Bits<3>,
    pub x1: Bits<3>,
    pub y1: Bits<3>,
}

/// Coordinates whose cursor and live counter an ADDRCRXY updates. Unselected
/// coordinates retain both values, even if their increment is nonzero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coordinates {
    pub x0: bool,
    pub y0: bool,
    pub x1: bool,
    pub y1: bool,
}

impl Coordinates {
    pub const NONE: Self = Self {
        x0: false,
        y0: false,
        x1: false,
        y1: false,
    };
    pub const ALL: Self = Self {
        x0: true,
        y0: true,
        x1: true,
        y1: true,
    };
    pub const ROWS: Self = Self {
        x0: false,
        y0: true,
        x1: false,
        y1: true,
    };
}

/// `SETADCXY`: the selected live counters and their cursor anchors, back to zero.
pub const fn zero(targets: Targets, coordinates: Coordinates) -> Instruction {
    typed::Setadcxy {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        x0: Bits::flag(coordinates.x0),
        y0: Bits::flag(coordinates.y0),
        x1: Bits::flag(coordinates.x1),
        y1: Bits::flag(coordinates.y1),
        ..typed::Setadcxy::ZERO
    }
    .encode()
}

/// `ADDRCRXY` advancing by nothing: the selected live counters, back to their cursor anchors.
pub const fn restore(targets: Targets, coordinates: Coordinates) -> Instruction {
    typed::Addrcrxy {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        x0: Bits::flag(coordinates.x0),
        y0: Bits::flag(coordinates.y0),
        x1: Bits::flag(coordinates.x1),
        y1: Bits::flag(coordinates.y1),
        ..typed::Addrcrxy::ZERO
    }
    .encode()
}

/// Increment live counters, leaving their cursor (`_Cr`) anchors unchanged.
pub const fn increment(targets: Targets, by: Xy) -> Instruction {
    typed::Incadcxy {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        x0_inc: by.x0,
        y0_inc: by.y0,
        x1_inc: by.x1,
        y1_inc: by.y1,
        ..typed::Incadcxy::ZERO
    }
    .encode()
}

/// Advance selected cursor anchors and restore their live counters to those
/// anchors. A zero increment restores a cursor without advancing it. An empty
/// coordinate mask is a silicon no-op, but the pinned simulator refuses it
/// (`ttsim-divergence.md`, row 74); portable programs select at least one.
/// Drain affected unpack/pack work before changing counters used by it.
pub const fn advance_cursor(targets: Targets, coordinates: Coordinates, by: Xy) -> Instruction {
    typed::Addrcrxy {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        x0: Bits::flag(coordinates.x0),
        y0: Bits::flag(coordinates.y0),
        x1: Bits::flag(coordinates.x1),
        y1: Bits::flag(coordinates.y1),
        x0_inc: by.x0,
        y0_inc: by.y0,
        x1_inc: by.x1,
        y1_inc: by.y1,
        ..typed::Addrcrxy::ZERO
    }
    .encode()
}

/// Increments for the input (0) and output/end (1) channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Zw {
    pub z0: Bits<3>,
    pub w0: Bits<3>,
    pub z1: Bits<3>,
    pub w1: Bits<3>,
}

/// Coordinates whose cursor and live counter an ADDRCRZW updates. Unselected
/// coordinates retain both values, even if their increment is nonzero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZwCoordinates {
    pub z0: bool,
    pub w0: bool,
    pub z1: bool,
    pub w1: bool,
}

impl ZwCoordinates {
    pub const NONE: Self = Self {
        z0: false,
        w0: false,
        z1: false,
        w1: false,
    };
    pub const ALL: Self = Self {
        z0: true,
        w0: true,
        z1: true,
        w1: true,
    };
    pub const ROWS: Self = Self {
        z0: false,
        w0: true,
        z1: false,
        w1: true,
    };
}

/// `SETADCZW`: the selected live counters and their cursor anchors, back to zero.
pub const fn zero_zw(targets: Targets, coordinates: ZwCoordinates) -> Instruction {
    typed::Setadczw {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        z0: Bits::flag(coordinates.z0),
        w0: Bits::flag(coordinates.w0),
        z1: Bits::flag(coordinates.z1),
        w1: Bits::flag(coordinates.w1),
        ..typed::Setadczw::ZERO
    }
    .encode()
}

/// `ADDRCRZW` advancing by nothing: the selected live counters, back to their cursor anchors.
pub const fn restore_zw(targets: Targets, coordinates: ZwCoordinates) -> Instruction {
    typed::Addrcrzw {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        z0: Bits::flag(coordinates.z0),
        w0: Bits::flag(coordinates.w0),
        z1: Bits::flag(coordinates.z1),
        w1: Bits::flag(coordinates.w1),
        ..typed::Addrcrzw::ZERO
    }
    .encode()
}

/// Increment live counters, leaving their cursor (`_Cr`) anchors unchanged.
pub const fn increment_zw(targets: Targets, by: Zw) -> Instruction {
    typed::Incadczw {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        z0_inc: by.z0,
        w0_inc: by.w0,
        z1_inc: by.z1,
        w1_inc: by.w1,
        ..typed::Incadczw::ZERO
    }
    .encode()
}

/// Advance selected cursor anchors and restore their live counters to those
/// anchors. A zero increment restores a cursor without advancing it. An empty
/// coordinate mask is a silicon no-op but the pinned simulator refuses it
/// (`ttsim-divergence.md`). Drain affected unpack/pack work before changing
/// counters used by it.
pub const fn advance_cursor_zw(
    targets: Targets,
    coordinates: ZwCoordinates,
    by: Zw,
) -> Instruction {
    typed::Addrcrzw {
        u0: targets.names(Targets::UNPACKER0),
        u1: targets.names(Targets::UNPACKER1),
        pk: targets.names(Targets::PACKERS),
        z0: Bits::flag(coordinates.z0),
        w0: Bits::flag(coordinates.w0),
        z1: Bits::flag(coordinates.z1),
        w1: Bits::flag(coordinates.w1),
        z0_inc: by.z0,
        w0_inc: by.w0,
        z1_inc: by.z1,
        w1_inc: by.w1,
        ..typed::Addrcrzw::ZERO
    }
    .encode()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::generated::{defs, encode};

    #[test]
    fn the_resets_are_the_encoders_with_every_value_zero() {
        for bits in 1..8 {
            let t = Targets(bits);
            let [u0, u1, pk] = [1, 2, 4].map(|b| u32::from(bits & b != 0));
            let y0 = Coordinates {
                y0: true,
                ..Coordinates::NONE
            };
            let set = encode::Setadcxy::ZERO.u0(u0).u1(u1).pk(pk);
            assert_eq!(set.y0(1).encode(), Ok(zero(t, y0)));
            let all = set.x0(1).y0(1).x1(1).y1(1).encode();
            assert_eq!(all, Ok(zero(t, Coordinates::ALL)));
            let set = encode::Setadczw::ZERO.u0(u0).u1(u1).pk(pk);
            let all = set.z0(1).w0(1).z1(1).w1(1).encode();
            assert_eq!(all, Ok(zero_zw(t, ZwCoordinates::ALL)));
            let back = advance_cursor(t, Coordinates::ROWS, Xy::default());
            assert_eq!(back, restore(t, Coordinates::ROWS));
            let back = advance_cursor_zw(t, ZwCoordinates::ROWS, Zw::default());
            assert_eq!(back, restore_zw(t, ZwCoordinates::ROWS));
        }
    }

    #[test]
    fn fields_are_placed_and_cross_thread_override_is_absent() {
        let by = Xy {
            x0: Bits::of::<7>(),
            y0: Bits::of::<6>(),
            x1: Bits::of::<5>(),
            y1: Bits::of::<4>(),
        };
        for bits in 1..8 {
            let targets = Targets(bits);
            for i in [
                increment(targets, by),
                advance_cursor(targets, Coordinates::ALL, by),
            ] {
                let field = |name| {
                    i.def()
                        .fields()
                        .iter()
                        .find(|f| f.name() == name)
                        .unwrap()
                        .extract(i.word())
                };
                assert_eq!(field("U0"), u32::from(bits & 1 != 0));
                assert_eq!(field("U1"), u32::from(bits & 2 != 0));
                assert_eq!(field("PK"), u32::from(bits & 4 != 0));
                assert_eq!(field("ThreadOverride"), 0);
                assert_eq!(field("X0Inc"), 7);
                assert_eq!(field("Y0Inc"), 6);
                assert_eq!(field("X1Inc"), 5);
                assert_eq!(field("Y1Inc"), 4);
            }
        }
        assert_eq!(
            increment(Targets::ALL, Xy::default()).def(),
            &defs::INCADCXY
        );
        let i = advance_cursor(Targets::ALL, Coordinates::ROWS, Xy::default());
        for f in i.def().fields() {
            if ["X0", "X1", "Y0", "Y1"].contains(&f.name()) {
                assert_eq!(f.extract(i.word()), u32::from(f.name().starts_with('Y')));
            }
        }
    }
    #[test]
    fn zw_fields_are_placed_and_cross_thread_override_is_absent() {
        let by = Zw {
            z0: Bits::of::<7>(),
            w0: Bits::of::<6>(),
            z1: Bits::of::<5>(),
            w1: Bits::of::<4>(),
        };
        for bits in 1..8 {
            let targets = Targets(bits);
            for i in [
                increment_zw(targets, by),
                advance_cursor_zw(targets, ZwCoordinates::ALL, by),
            ] {
                let field = |name| {
                    i.def()
                        .fields()
                        .iter()
                        .find(|f| f.name() == name)
                        .unwrap()
                        .extract(i.word())
                };
                assert_eq!(field("U0"), u32::from(bits & 1 != 0));
                assert_eq!(field("U1"), u32::from(bits & 2 != 0));
                assert_eq!(field("PK"), u32::from(bits & 4 != 0));
                assert_eq!(field("ThreadOverride"), 0);
                assert_eq!(field("Z0Inc"), 7);
                assert_eq!(field("W0Inc"), 6);
                assert_eq!(field("Z1Inc"), 5);
                assert_eq!(field("W1Inc"), 4);
            }
        }
        assert_eq!(
            increment_zw(Targets::ALL, Zw::default()).def(),
            &defs::INCADCZW
        );
        let i = advance_cursor_zw(Targets::ALL, ZwCoordinates::ROWS, Zw::default());
        for f in i.def().fields() {
            if ["Z0", "Z1", "W0", "W1"].contains(&f.name()) {
                assert_eq!(f.extract(i.word()), u32::from(f.name().starts_with('W')));
            }
        }
    }
    #[test]
    fn zw_all_increments_and_coordinate_masks_encode_without_override() {
        for bits in 1..8 {
            for n in 0..8 {
                let by = Zw {
                    z0: Bits::new(n).unwrap(),
                    w0: Bits::new(n).unwrap(),
                    z1: Bits::new(n).unwrap(),
                    w1: Bits::new(n).unwrap(),
                };
                for mask in 0..16 {
                    let coords = ZwCoordinates {
                        z0: mask & 1 != 0,
                        w0: mask & 2 != 0,
                        z1: mask & 4 != 0,
                        w1: mask & 8 != 0,
                    };
                    let i = advance_cursor_zw(Targets(bits), coords, by);
                    for (name, value) in [
                        ("Z0", mask & 1),
                        ("W0", (mask >> 1) & 1),
                        ("Z1", (mask >> 2) & 1),
                        ("W1", (mask >> 3) & 1),
                        ("Z0Inc", n),
                        ("W0Inc", n),
                        ("Z1Inc", n),
                        ("W1Inc", n),
                        ("ThreadOverride", 0),
                    ] {
                        let field = i.def().fields().iter().find(|f| f.name() == name).unwrap();
                        assert_eq!(field.extract(i.word()), value);
                    }
                    let live = increment_zw(Targets(bits), by);
                    let field = |name| {
                        let field = live.def().fields().iter().find(|f| f.name() == name);
                        field.unwrap().extract(live.word())
                    };
                    let steps = ["Z0Inc", "W0Inc", "Z1Inc", "W1Inc"].map(field);
                    assert_eq!(steps, [n; 4]);
                }
            }
        }
    }
}
