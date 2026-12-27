#![doc = include_str!("../README.md")]

use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

/// The method gives back every tensor allocated during it when it returns `Err`: see the crate's
/// documentation. For a `&mut self` method of `tt_kernels::session::Session` that returns a
/// `Result`.
#[proc_macro_attribute]
pub fn all_or_nothing(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return refusal("`all_or_nothing` takes no arguments");
    }
    let mut tokens: Vec<TokenTree> = item.into_iter().collect();
    let body = match tokens.pop() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => g,
        _ => return refusal("`all_or_nothing` is for a method with a body"),
    };
    let Some(result) = result_type(&tokens) else {
        return refusal("`all_or_nothing` is for a method that returns a `Result`");
    };
    // `self` as the method's own tokens name it: a macro's `self` would be another.
    let this = TokenStream::from(TokenTree::Ident(Ident::new("self", Span::call_site())));
    let span = body.span();
    let body = TokenStream::from(TokenTree::Group(body));
    let mut wrapped = TokenStream::new();
    let code = |s: &str| s.parse::<TokenStream>().expect("the wrapper's own tokens");
    wrapped.extend(code("let __op ="));
    wrapped.extend(this.clone());
    wrapped.extend(code(
        ".open_op(); #[allow(clippy::redundant_closure_call)] let __made:",
    ));
    wrapped.extend(result.clone());
    wrapped.extend(code("= "));
    let mut closure = code("|| ->");
    closure.extend(result);
    closure.extend(body);
    wrapped.extend([TokenTree::Group(Group::new(
        Delimiter::Parenthesis,
        closure,
    ))]);
    wrapped.extend(code("();"));
    wrapped.extend(this);
    wrapped.extend(code(".close_op(__op, __made.is_err()); __made"));
    let mut block = Group::new(Delimiter::Brace, wrapped);
    block.set_span(span);
    tokens.push(TokenTree::Group(block));
    tokens.into_iter().collect()
}

/// The tokens between the signature's `->` and its `where` or end. The arguments are one group, so
/// an `->` of theirs is not seen; one in the generics' bounds comes before that group.
fn result_type(signature: &[TokenTree]) -> Option<TokenStream> {
    let arguments = signature.iter().position(
        |t| matches!(t, TokenTree::Group(g) if g.delimiter() == Delimiter::Parenthesis && takes_self(g)),
    )?;
    let after = &signature[arguments + 1..];
    let [TokenTree::Punct(dash), TokenTree::Punct(angle), result @ ..] = after else {
        return None;
    };
    if (dash.as_char(), angle.as_char()) != ('-', '>') {
        return None;
    }
    let end = result
        .iter()
        .position(|t| matches!(t, TokenTree::Ident(i) if i.to_string() == "where"))
        .unwrap_or(result.len());
    Some(result[..end].iter().cloned().collect())
}

/// Whether a parenthesised group is a method's arguments, `&mut self` first.
fn takes_self(arguments: &Group) -> bool {
    let mut first = arguments
        .stream()
        .into_iter()
        .take(3)
        .map(|t| t.to_string());
    [first.next(), first.next(), first.next()].map(|t| t.unwrap_or_default())
        == ["&", "mut", "self"]
}

fn refusal(why: &str) -> TokenStream {
    format!("compile_error!({why:?});")
        .parse()
        .expect("a compile error's tokens")
}
