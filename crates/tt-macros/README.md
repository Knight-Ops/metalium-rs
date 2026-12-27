# tt-macros

One attribute, `#[all_or_nothing]`, for the methods of `tt_kernels::session::Session` that allocate GDDR.

A `DramTensor` has no `Drop`: it is freed only by `Session::free`. So a method that allocates and then returns
early with `?` would keep what it had allocated, and a caller that carries on would have less memory after every
failure. Under the attribute, a method that returns `Err` gives back every tensor allocated during it.

```rust,ignore
#[all_or_nothing]
pub fn norm(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
    let packed = self.pack_row(a)?;
    let out = self.statistic(&packed)?; // `packed` is given back if this fails
    self.free(packed)?;
    Ok(out)
}
```

The body becomes a closure between `Session::open_op` and `Session::close_op`, which hold the rules (what a nested
op keeps, what the session's own caches keep). Success is unchanged: temporaries are still the method's to free.

Every public method that allocates needs it. Without it, a debug build panics at the allocation.
