//! Error codes a card's firmware leaves in a word of L1.

/// A type for one word of error codes, from its list: the codes as constants of the type and, for
/// firmware and for a word read back, as bare words; a code's name; `Display`, `Error`, and the
/// conversion into the word, so that `?` in a function that returns the word takes the type.
///
/// A word and not an `enum`: what a card left may be a code no list holds, and the movers' checks,
/// which run on the card too, compile to the code they are with a bare word.
macro_rules! error_codes {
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

            /// The error a card's nonzero error word stands for, one of the codes above or not.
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

        impl From<$name> for u32 {
            #[inline(always)]
            fn from(e: $name) -> u32 {
                e.word()
            }
        }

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

        impl core::error::Error for $name {}
    };
}
pub(crate) use error_codes;
