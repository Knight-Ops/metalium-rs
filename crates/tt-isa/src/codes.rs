//! Codes a card's firmware leaves in a word of L1: why it stopped, what it did last.

/// A type for one word of codes, from its list: the codes as constants of the type and, for a word
/// read back, as bare words; a code's name; `Display`; and the conversions to and from the word.
///
/// A word and not an `enum`: what a card left may be a code no list holds, and the movers' checks,
/// which run on the card too, compile to the code they are with a bare word.
macro_rules! word_codes {
    (
        $(#[$type_doc:meta])*
        pub struct $name:ident;
        $( $(#[$doc:meta])* $code:ident = $word:expr; )+
    ) => {
        $(#[$type_doc])*
        #[derive(Copy, Clone, Eq, PartialEq)]
        #[repr(transparent)]
        pub struct $name(u32);

        impl $name {
            $( $(#[$doc])* pub const $code: $name = $name($word); )+

            /// The code a card's nonzero word stands for, one of those above or not.
            #[inline(always)]
            pub const fn from_word(word: u32) -> Self {
                $name(word)
            }

            /// The word a card leaves for it.
            #[inline(always)]
            pub const fn word(self) -> u32 {
                self.0
            }

            /// Its name, for reports: "none" for zero, "unknown" for a word that is no code.
            pub const fn name(self) -> &'static str {
                match self {
                    $( $name::$code => stringify!($code), )+
                    $name(0) => "none",
                    _ => "unknown",
                }
            }
        }

        $(
            #[doc = concat!("[`", stringify!($name), "::", stringify!($code), "`] as its word.")]
            pub const $code: u32 = $name::$code.word();
        )+

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "code {}, {}", self.word(), self.name())
            }
        }

        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{}({} = {})", stringify!($name), self.name(), self.word())
            }
        }
    };
}
pub(crate) use word_codes;
