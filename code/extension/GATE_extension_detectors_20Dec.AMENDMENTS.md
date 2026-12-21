<!-- Public copy: one account name and one wording change removed; content otherwise unchanged. -->
# Gate X amendments (all made BEFORE any metadata readout)

## A1. LUMINA numeric precision (2026-12-20 18:36 IST)
- Kernel v1 (lumina-l2-7b-ragtruth) loaded fp16 weights. It stopped on the first response:
  - lumina.py's MMD multiplies fp32 top-k probabilities with fp16 embeddings ("expected mat1 and mat2 to have the same dtype").
  - No score was written.
- Second issue, found in a local test: with fp16 logit-lens probabilities, lumina.py's entropy clamp (1e-8) underflows to 0, so the entropy (and IPR) is NaN.
- Cause: lumina.py assumes fp32 outputs. Its README loads the model without a dtype, i.e. fp32.
- Full fp32 does not fit 2xT4. v2 therefore keeps fp16 weights but wraps lm_head and the embedding lookup LUMINA calls so they return fp32.
  - lumina.py is unmodified.
  - Device map: layers 0-27 on GPU 0; layers 28-31, embeddings, norm and lm_head on GPU 1.
  - Added a stop rule: any non-finite score ends the run.
- Dry run (tiny Llama, fp16, CPU): finite scores, close to the fp32 dry run.
- This is a numeric-precision deviation, not a method change.

## A2. Hashes of what was actually pushed
- The FROZEN.txt kernel hash covers the body files at freezing.
- LUMINA v1 was pushed before the huggingface_hub pin was added to its body. v1 produced no scores.
- Pushed run.py files (common.py + body, as uploaded):
```
7f4cbd6a37d3033315282f5f6c30571f1500b6d04ae026d38285eba6fa3f1ac9  push/lumina-l2-7b-ragtruth/run.py
f04b869d1d3f5b450ccac2063a7738db22f610ba1d47588c713a3b8e6f0b80bb  push/raglens-encode-a/run.py
ad65aa933a56faf286b87931a4208608d29fb9a1088df05e4c27e2c8d960682e  push/raglens-encode-b/run.py
010dde40f9e0a2e98de02476f502da6179e5781743fedba3063de2868e576e27  push/raglens-fit-main/run.py
01be22979e7fbf9688e05197b8e383bce7372a27d285cbe582ed83cb8360ce23  push/raglens-fit-r0/run.py
1115f316a2b715962ebf554fdf6f9af79edd96474ebef0f50a20817beff43028  push/raglens-fit-r1/run.py
17e3202b6c0c2ba40f325ccba1a9b4bd8b5c172c770b57d9c8e7378b839ba65a  push/raglens-fit-r2/run.py
16b2fedbd04779069b8f3d514e316fb72f630d0e35a3cd1f6e7f83648b543516  push/raglens-fit-r3/run.py
```
- Pushed versions:
  - LUMINA = v2;
  - raglens-encode-a and raglens-encode-b = v1;
  - fit kernels not yet pushed.

## A3. Correction to §9 (RAGLens pilot)
- The pilot compares our encoder against RAGLens's own encode_outputs on the same truncated model. It therefore checks the chunked answer-span SAE change only.
- The truncation after layer 15 is exact by causality (later layers cannot affect layer 15's output). It is not checked empirically.

## A4. RAGLens encode kernels v2 (2026-12-20 18:38 IST)
- v1 of both kernels stopped under the pilot rule (CUDA out of memory loading the SAE), before encoding any item.
  - Cause: the full 32-layer model was loaded onto one T4 and then truncated, which fragmented memory.
- v2 changes:
  - Only layers 0-15 are loaded (from_pretrained with num_hidden_layers=16).
  - expandable_segments allocator.
  - The two GPU threads load one at a time.
- New pilot check, answering A3: layer-15 output of the full 32-layer model vs the 16-layer model on 2 short items, fp16. The run stops if max |diff| > 1e-3.
- Pushed run.py SHA-256:
```
6cd3da1cac552aff211c5a90e84872e3e306c4ac0fd956f2fbb062119ee81930  push/raglens-encode-a/run.py
7485f7bdadbf4e9b8cc6f1af6c15cc7c15c2cda2faf3118e02541a76b2fe8449  push/raglens-encode-b/run.py
```

## A5. Re-queue (2026-12-20 18:50 IST)
- On request, the three still-queued kernels were deleted and re-pushed under the same names. They had never started and had no outputs.
- The run.py files are unchanged; the SHA-256 values are those in A2 (LUMINA) and A4 (RAGLens).

## A6. RAGLens encode v3 (2026-12-20 19:12 IST)
- v2 of both kernels stopped under the pilot rule before encoding anything. The truncation check had PASSED on the real model (max |diff| 0.0 at layer 15). Then CUDA ran out of memory while the SAE was loading: sparsify builds the encoder and a decoder copy on the GPU, then loads the file.
- v3 loads the SAE encoder and b_dec only (load_from_disk with decoder=False) on CPU, then moves them to the GPU.
- Pre-activations need only encoder.weight, encoder.bias and b_dec. Checked: pre_acts identical (max |diff| 0.0) to the full load.
- Pushed run.py SHA-256:
```
46202e8c3f5e1e4572a56fcd71bc2ddeae0643c234d97bcaf0f329afec24e7fe  push/raglens-encode-a/run.py
fcc277ea198d42c6d473a29a23a30dd3ed62f11adcc536f1c6399bfe278142e0  push/raglens-encode-b/run.py
```

## A7. RAGLens fit kernels (2026-12-20 21:50 IST)
- Encode part A COMPLETE, in bf16 (pilot: equivalence max |diff| 0.0, truncation 0.0, 2.6 h projected).
- Added MODE=llama: fits S_llama from part A only (the same code path as main, restricted to that setting), so the primary score does not wait for part B. The R kernels also use part A only.
- Pushed run.py SHA-256:
```
e44f4532499b734ffb954f849057ac662ede01699f8da4134c558352ac622cf9  push/raglens-fit-llama/run.py
749c63c789a6124ddeea44226d1fa3d4f52d60481c6397f8f8dc2fe3dfb9ea21  push/raglens-fit-main/run.py
0e36a94c2f2f1af985aa5d9872702af2c09b09585341a6e55f7c9a56499baa98  push/raglens-fit-r0/run.py
244e542cf7d6ab68a56befa1a3016769b967c2119484588b5935d1f86c157f17  push/raglens-fit-r1/run.py
8ab65dea8bee6a806e9e79ab42810502189a894fe8762f614a39c558d1092d4e  push/raglens-fit-r2/run.py
992bcd6ef14efb1bbde0d238b970068dfc294c4fb4449da17b0e757696b761fd  push/raglens-fit-r3/run.py
```
