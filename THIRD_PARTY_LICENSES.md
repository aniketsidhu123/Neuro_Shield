# Third-Party Licenses and Attribution

## `src/model/qwen2_hooked.rs`

`src/model/qwen2_hooked.rs` is adapted from `candle-transformers` v0.11.1
(`src/models/quantized_qwen2.rs`), published by The Hugging Face / Candle Authors
at <https://github.com/huggingface/candle> under the dual **MIT OR Apache-2.0**
license.

### Summary of modifications relative to `candle-transformers` 0.11.1

1. Added `ModelDims` and tensor-shape cross-checks against GGUF metadata during loading.
2. Added the `PrefillHook` trait (`wants`, `on_final_row`) and `HookedQwen2::forward_hooked`, exposing the post-MLP residual tensor (`(h + residual)` after the second residual addition of a transformer block) before passing it to the next block.
3. Restricted optional editing to the final prompt position `(0, T - 1, :)`, preserving earlier sequence positions `[0, 0..T-1, :]` unchanged.
4. Added `cached_len()` to verify KV-cache resets between runs and comparison arms.

### Upstream MIT License Notice

```text
Copyright (c) 2023-present Hugging Face

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
