# unmerge

**Turns a merged LoRA model back into a tiny file, and rebuilds the full checkpoint from it bit for bit.**

I checked 209 random fine-tunes of seven popular models on the Hugging Face Hub: 52 of them, one in four, are the public base model with a LoRA merged in. Each is stored as a full copy: gigabytes, for a few megabytes of change. Without the adapter, that change cannot simply be subtracted out again, because the sum has been rounded to bf16 or f16.

unmerge recovers it from the rounding itself, well enough that the whole file comes back identical.

```
unmerge pack   Qwen/Qwen2.5-0.5B-Instruct ./my-merged-model -o my.unmerge
unmerge unpack my.unmerge Qwen/Qwen2.5-0.5B-Instruct -o ./rebuilt      # checked against SHA-256
unmerge adapter my.unmerge -o ./adapter                                 # the update as a PEFT LoRA
```

```
$ unmerge show my.unmerge
my.unmerge: 988.1 MB -> 20.6 MB (47.9x smaller)
    122 tensors unchanged          272.4 MB -> 0 B
    168 tensors low-rank change    715.7 MB -> 20.6 MB
  ranks: 16 (168x)
```

## Results

Real models from the Hub, whole checkpoints, sizes in MB. They are the first ones in the survey's random order, not the best ones. **Every rebuilt file is byte-identical to the original.**

| model | rank | original | XOR + zstd | integer difference | **unmerge** | vs best rival |
|---|---|---|---|---|---|---|
| [Mattimax/DAC5.8-0.5B](https://huggingface.co/Mattimax/DAC5.8-0.5B) | 32 | 988 | 286 | 208 | **28.3** | 7.4x |
| [McK41/vesta-2.2](https://huggingface.co/McK41/vesta-2.2) | 32 | 988 | 332 | 259 | **30.8** | 8.4x |
| [Nanthasit/sakthai-context-0.5b-merged-v8](https://huggingface.co/Nanthasit/sakthai-context-0.5b-merged-v8) | 16 | 988 | 523 | 453 | **20.6** | 22.0x |
| [MubitLabs/Mubit-Browser-Qwen3-0.6B-RouterGuard](https://huggingface.co/MubitLabs/Mubit-Browser-Qwen3-0.6B-RouterGuard) | 32 | 1,192 | 337 | 241 | **32.9** | 7.3x |
| [sengtha/Qwen3-0.6B-khm-ft3](https://huggingface.co/sengtha/Qwen3-0.6B-khm-ft3) | 16 | 948 | 519 | 433 | **76.0** | 5.7x |
| [ipartzix/qwen3-0.6b-banking77-v1](https://huggingface.co/ipartzix/qwen3-0.6b-banking77-v1) | 16 | 1,192 | 562 | 463 | **22.7** | 20.4x |
| [Zack-Z/llama32_1bi_CoTsft_rs0_1_5cut_gem3all_e2](https://huggingface.co/Zack-Z/llama32_1bi_CoTsft_rs0_1_5cut_gem3all_e2) | 16 | 2,472 | 1,226 | 1,072 | **28.6** | 37.5x |
| [mlkro/Llama-3.2-1B-Instruct-EN-SynthDolly-2C](https://huggingface.co/mlkro/Llama-3.2-1B-Instruct-EN-SynthDolly-2C) | 16 | 2,472 | 513 | 303 | **19.9** | 15.2x |
| [kodetr/stunting-7B-Mistral-v2](https://huggingface.co/kodetr/stunting-7B-Mistral-v2) | 8 | 14,496 | 8,826 | 7,751 | **65.8** | 118x |
| [kaushik-harsh-99/Math-Instruct-v1](https://huggingface.co/kaushik-harsh-99/Math-Instruct-v1) | full fine-tune | 1,192 | 701 | 596 | **596** | 1.0x |
| [faridbagheri/qwen3-0.6b-masakhapos-yoruba-full-ft](https://huggingface.co/faridbagheri/qwen3-0.6b-masakhapos-yoruba-full-ft) | full fine-tune | 1,192 | 191 | 92.3 | **92.3** | 1.0x |

On the nine merged LoRAs unmerge is 5.7 to 118 times smaller than the best lossless rival (median 15.2x) and 12 to 220 times smaller than the original file. The 7B model is an easy case: its rank is 8, while nine of the other twelve merged LoRAs the survey found for that base have rank 16. `Qwen3-0.6B-khm-ft3` also has a trimmed vocabulary; 54 of its 76 MB are the embedding table, which no longer lines up with the base. On full fine-tunes it is no better and no worse than its fallback.

- **XOR + zstd** is the method of [ZipLLM's BitX](https://arxiv.org/abs/2505.06252): XOR with the base, then zstd (level 12, best of plain and split byte planes).
- **Integer difference** is the approach of [FM-Delta](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7b75a7339dfb256ee4b4bec028a6890b-Abstract-Conference.html) and [ULPack](https://arxiv.org/abs/2610.14184): how many representable numbers apart the two weights are, entropy-coded given the size of the base weight. This is my implementation, not theirs. It is also what unmerge falls back to when a change is not low rank.

Against [baguet-rewind](https://github.com/soilore/baguet-rewind), on the LoRA workload its README publishes (regenerated from the same seed; I did not run the package): it reports 453 KB, unmerge needs **32.7 KB**.

**Is the fit worth it?** A plain SVD of the difference, which is how adapters are usually extracted, plus the same corrections needs 1.4 to 4.0 times the space. It leaves 5 to 19% of the weights one or more steps off; the interval fit leaves 0.3 to 9% (averaged over matrices).

**Time**, on an M1 Pro laptop (`--device mps`): the 1 GB models pack in 3 to 5 minutes and unpack, with all checks, in 35 to 59 seconds. The 2.5 GB Llama models took under 6 minutes and about 70 seconds, the 7B model 37 minutes and 8.5 minutes. The laptop was also in use for other work, and the models were packed in pieces of about 250 MB (`benchmarks/stream.py`), because its disk could not hold the largest ones.

### How common are merged LoRAs?

Thirty random fine-tunes of each of seven popular bases (29 for Mistral), checked on the top-left corner of one attention and one MLP matrix (`benchmarks/survey.py`). A model counts if, for either matrix, the part of the change above rounding noise has at most a fifth of the full rank and explains at least 80% of the stored weights exactly.

| base | merged LoRAs |
|---|---|
| Mistral-7B-Instruct-v0.3 | 13 of 29 |
| Llama-3.2-1B-Instruct | 8 of 30 |
| Qwen2.5-1.5B-Instruct | 8 of 30 |
| Qwen2.5-0.5B-Instruct | 7 of 30 |
| Qwen3-0.6B | 6 of 30 |
| SmolLM2-360M-Instruct | 6 of 30 |
| Llama-3.1-8B-Instruct | 4 of 30 |

## How it works

**The idea.** A merged weight is `round(W + BA)`. The stored number does not give `W + BA`, but it does give an interval that contains it. A 896 × 4864 matrix gives 4.4 million intervals, and a rank-32 update has only 184,000 unknowns. So the intervals pin the factors down far more tightly than one rounding step.

1. **Find the rank.** Scale the difference so that rounding noise is even, take its SVD, and count the singular values larger than noise of that size could produce. Where it is close, unmerge draws random rounding errors of exactly these sizes and measures them, because a few very large weights make the noise uneven.
2. **Fit.** Move B and A to shrink the total distance by which entries miss their interval. This is convex in each factor, so the two are solved in turn, with a smooth loss that sharpens step by step.
3. **Round the factors to integers**, with finer steps for stronger directions and the overall precision chosen by measuring the final size.
4. **Correct the rest.** Predict every weight as `round(W + BA)` and store the misses. Misses are not random: they sit where the prediction is close to a rounding edge. The coder uses that distance, which the reader can also compute.

**Why it is exact on any machine.** Floating-point matrix products differ between CPUs, GPUs and BLAS versions, so a prediction that depended on one would not be repeatable. Here the factors are integers times powers of two, sized so that every partial sum fits in 53 bits. The product is then exact in any order. Everything after it is single IEEE operations.

## Limits

- **If you still have the adapter, keep the adapter.** This is for merged checkpoints that already exist, or when you must get the same bytes back.
- It needs the exact base model that was used. Every base tensor is checked before it is used.
- Full fine-tunes are not low rank. They still pack losslessly, but no better than the methods above.
- Two LoRAs merged one after the other look like one of higher rank. If there was a cast in between, or the merge went through a quantised base, the fit gets worse and corrections grow.
- **The exported adapter is as good as the rounding allows, and no better.** On four public adapters merged with PEFT in bf16 (`benchmarks/truth.py`, twelve matrices each), the recovered update was off by 0.10%, 0.20%, 0.77% and 34%; plain SVD at the same rank gives 0.25%, 1.2%, 2.6% and 44%. The last adapter had changed the weights by only 0.15%, mostly less than one rounding step. What rounding erased cannot be recovered. The merged weights are rebuilt exactly in all cases.
- The rank it reports can be a few too high, mostly for weak updates of rank 1, whose rounding errors form patterns of their own. That costs a little space and nothing else.
- Works on BF16, F16 and F32 safetensors. Quantised checkpoints (GPTQ, GGUF) are not supported. Matrices above 67 million entries are never treated as low rank.

## Prior work

Lossless storage against a base: ZipLLM, FM-Delta, ULPack, baguet-rewind. None of them models the change as low rank. Extracting an adapter: [mergekit](https://github.com/arcee-ai/mergekit)'s `mergekit-extract-lora` takes an SVD at a rank you choose, and [D-QRELO](https://arxiv.org/abs/2604.16940) adds a one-bit part; both are approximate. What is new here is using the rounding intervals to recover the update, and closing the gap to bit-exact.

## Install and test

```
pip install "unmerge[pack,hub] @ git+https://github.com/abishek-ctrl/unmerge"
uv sync && uv run pytest
```

Unpacking needs only NumPy. Packing needs PyTorch; add `--device cuda` or `--device mps` to speed up the fit.

77 tests: every 16-bit pattern through the number code, rounding compared with PyTorch, damaged files, wrong bases, and a real PEFT merge rebuilt byte for byte. `benchmarks/summary.py` prints the numbers quoted here from the raw results in `benchmarks/results`.

To repeat them: `uv sync --group bench`, download a base and a model from `benchmarks/models.py`, then `python benchmarks/run.py BASE_FOLDER MODEL_FOLDER MODEL_ID mps`. For models too large for your disk, `python benchmarks/stream.py BASE_ID MODEL_ID mps` downloads, packs, rebuilds and deletes one piece at a time, and goes on where it was stopped.

MIT licence.
