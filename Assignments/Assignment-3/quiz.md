# ADRL Assignment 3: Quiz

**Note on 4.3.** The submitted PPO _code_ says `learning_rate = 3e-4`, but the PPO _outputs_ come from the lr = 1e-4 run, because that cell was edited and not re-run. If asked, say: "the reported PPO numbers are from lr 1e-4". All other outputs match their code.

---

## 0. The setup in one page

|           | Phase 1 (byte LM)                                                                    | Phase 2 (PEFT)                                                         | Phase 3 (SSM)                                                    | Phase 4 (RL)                                                                               |
| --------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| **Data**  | Itihasa `sn` field as UTF-8 bytes, vocab 256                                         | Itihasa `en` field (bytes)                                             | Speech Commands v0.02, 10 keywords, raw 16 kHz, L = 16000        | Synthetic CLI corpus: 12 templates, 20 files, 8 dirs, 6 ints                               |
| **Model** | 6 layers, d = 384, 6 heads (d_h = 64), SwiGLU 1024, ctx 256, **10,818,432 params**   | frozen Phase-1 RoPE model + adapters on W_q, W_v                       | H = 64 channels, N = 16 states, 4 blocks, **35,082 params** each | fresh Phase-1 arch: 4 layers, d = 256, 4 heads, SwiGLU 704, ctx 128                        |
| **Train** | 6000 steps, batch 128, AdamW lr 3e-4, 200 warm-up + cosine to 10%, wd 1e-4, clip 1.0 | 500 steps (probe at 100), batch 128; adapters lr 1e-3, full FT lr 3e-4 | 8000 steps, batch 16, lr 2e-3, 500 warm-up + cosine              | SFT 125 steps (1 epoch, batch 64); RM 2000 steps; DPO / PPO / GRPO 500 gradient steps each |

**Global facts**

- **Seeds.** 2026 everywhere (Python, NumPy, torch, CUDA), plus a dedicated `torch.Generator(2026)` immediately before each fixed-noise task.
- **No banned libraries.** No transformers / peft / trl / mamba-ssm / bitsandbytes / flash-attn / tokenizers / scipy.linalg.expm.
- **Fused attention.** `F.scaled_dot_product_attention` is used **only** in the 1.1 check, never inside the model.
- **Safety.** Nothing from the CLI corpus or the policy is ever executed. The verifier is a pure string function.

---

## 1. Key numbers (likely fill-in-the-blank targets)

### 1.1 Attention & RoPE

| quantity                                          | value                                             |
| ------------------------------------------------- | ------------------------------------------------- |
| RoPE deviation, float64 / float32                 | 4.4e-14 / 1.8e-5                                  |
| max \|ours − SDPA\|                               | 1.788e-7                                          |
| parameter count                                   | **10,818,432** = 6 × 1,770,240 + 2 × 98,304 + 384 |
| layer 1, head 4 logits: trace with / without RoPE | −70.288506 / −70.288498 → **trace is invariant**  |
| entry (17,3) with / without RoPE                  | −0.328175 / −0.510720 → changes                   |

### 1.2 Training, bpb, length generalisation

| quantity                                 | value                                                            |
| ---------------------------------------- | ---------------------------------------------------------------- |
| continuation-byte fraction (train)       | **0.6392**                                                       |
| distinct byte values                     | **106** of 256 (so **150** absent)                               |
| loss at Epoch 1, Batch 1                 | must be ≈ **ln 256 = 5.545**; here **5.829** (RoPE), 5.768 (abs) |
| log-partition term / predicted           | 5.607 / **5.622** = ln 256 + σ²/2, σ² = 0.02² × 384 = 0.1536     |
| final val bpb                            | RoPE **0.784**, absolute **0.838**                               |
| val accuracy, lead / continuation (RoPE) | **0.963 / 0.734** (first cont. 0.882, last cont. 0.586)          |
| test bpb L = 256 / 1024                  | RoPE **0.764 / 1.051**; absolute **0.821 / 2.857**               |
| absolute at L = 512                      | 2.124 (breaks as soon as positions wrap)                         |

### 1.3 KV cache & samplers

| quantity                           | value                                                                                  |
| ---------------------------------- | -------------------------------------------------------------------------------------- |
| prompt                             | `तस्य स` (16 bytes = 4 codepoints × 3 + space + 3)                                     |
| max logit diff, full vs cached     | **9.2e-6**, strings identical                                                          |
| speedup                            | CPU ~30–60×; GPU ~1× (launch-latency bound)                                            |
| top-p = 0.9 nucleus size at step 1 | **1**                                                                                  |
| valid UTF-8 (strict)               | **2 of 4**; the other 2 only have the final codepoint cut (128 is not a multiple of 3) |

### 2.1 LoRA

| quantity                              | value                                                 |
| ------------------------------------- | ----------------------------------------------------- |
| frozen English val bpb                | **12.61** (worse than uniform, 8)                     |
| r = 4 trainable / total / ratio       | **36,864 / 10,855,296 / 3.40e-3**                     |
| trainable formula                     | r × (384 + 384) × 2 matrices × 6 layers = **9,216 r** |
| ‖ΔW‖\_F final-layer W_q, step 0 / 100 | **0 / 2.488**                                         |
| merge max diff                        | 1.96e-5                                               |
| sweep r = 1, 2, 4, 8, 16              | 4.422, 4.240, **4.135**, 4.122, 4.194                 |
| full fine-tune                        | **1.653**                                             |

### 2.2 DoRA

| quantity                    | value                                                 |
| --------------------------- | ----------------------------------------------------- |
| ‖m‖₂ init / after 100 steps | **14.8428 / 14.8314**                                 |
| max \|Δm\| any component    | **0.121**                                             |
| trainable                   | **41,472** (= 36,864 + 4,608, where 4,608 = 384 × 12) |
| English bpb                 | DoRA **4.242** vs LoRA 4.135                          |

### 2.3 NF4

| quantity                                      | value                                                                                                                      |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| levels                                        | −1, −0.6962, −0.5251, −0.3949, −0.2844, −0.1848, −0.0910, **0**, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1 |
| construction                                  | 8 positive + 7 negative quantiles of N(0,1) + exact 0, p_max = 0.9677                                                      |
| final W_q blocks                              | **2,304** = 384²/64                                                                                                        |
| dequant error max / mean                      | **0.0215 / 0.0027**                                                                                                        |
| Sanskrit bpb fp32 / NF4 (no adapters)         | **0.784 / 0.797** (+1.6%)                                                                                                  |
| memory fp32 / NF4                             | **43.27 MB / 6.78 MB**                                                                                                     |
| English bpb after LoRA r = 4, fp32 / NF4 base | **4.135 / 4.168**                                                                                                          |

### 3.1 ZOH & S4D

| quantity                            | value                                    |
| ----------------------------------- | ---------------------------------------- |
| max Ā (A = diag(−1..−16), Δ = 0.01) | **0.9900498337 = e^−0.01**               |
| B̄ − ΔB at A → 0                     | 5e-14                                    |
| \|Ā_3\|, channel 0                  | **0.99862479 = e^(−Δ₀/2)**, Δ₀ = 2.75e-3 |
| states with \|Ā\| > 0.9999          | **0** (max possible e^(−5e-4) ≈ 0.9995)  |
| kernel horizon, channel 0           | **4796 samples ≈ 300 ms** (t/16 ms)      |

### 3.2 Scan & scaling

| quantity                                           | value                                     |
| -------------------------------------------------- | ----------------------------------------- |
| scan rounds at L = 16000                           | **14** = ⌈log₂ 16000⌉                     |
| clip 0 ("yes"): \|naive − scan\| / \|naive − FFT\| | **5.3e-16 / 2.8e-15**                     |
| peak memory scan / FFT                             | **~2.0 GB / ~0.5 GB**                     |
| peak-memory slopes, SSM / attention                | **0.94 / 1.83** (linear vs quadratic)     |
| score matrix at L = 16000, 4 heads, fp32           | **4.096 GB** = 4 × 4 × 16000² bytes       |
| first L where attention fails                      | **64,000** (OOM; L = 32,000 used 63.5 GB) |

### 3.3 Selection

| quantity                      | value                                                 |
| ----------------------------- | ----------------------------------------------------- |
| test accuracy LTI / selective | **0.846 / 0.861**                                     |
| params total / mixer (both)   | **35,082 / 17,024** (4,256 per block = 2N + 2H + 4HN) |
| Δ mean ratio speech / silence | **0.9997**                                            |
| Δ std ratio speech / silence  | **15.5**                                              |
| chunked scan vs loop          | 8.9e-16                                               |

### 4.1 SFT & RM

| quantity                                      | value                                              |
| --------------------------------------------- | -------------------------------------------------- |
| prompt space / train distinct / val distinct  | **672 / 536 / 126** (20% of slot combos held out)  |
| masked fraction (padded)                      | **0.8545** = 1 − (17.62 + 1)/128                   |
| masked fraction (excluding padding)           | 0.666                                              |
| unique gold commands / mean completion length | **536 / 17.62 bytes**                              |
| SFT val exact match = mean verifier reward    | **0.192**; unsafe 0                                |
| RM loss Epoch 1, Batch 1                      | **0.693147 = ln 2**                                |
| RM held-out accuracy / mean margin            | **0.954 / 12.66**                                  |
| per operator M1 / M2 / M3 / M4                | 0.988 / **0.887** / 0.957 / 0.981 → **M2 hardest** |

### 4.2 DPO (LoRA r = 8 on W_q, W_v, lr 5e-5, 500 steps)

| β    | margin | val exact match | seq. KL (nats) | unsafe |
| ---- | ------ | --------------- | -------------- | ------ |
| 0.05 | 0.231  | 0.075           | 7.26           | 0      |
| 0.1  | 0.445  | 0.079           | 6.27           | 0      |
| 0.5  | 1.617  | 0.129           | 2.93           | 0      |

- Reference vs SFT logit gap: **exactly 0**.
- Loss at step 0: **ln 2**.

### 4.3 PPO

| quantity                                    | value                                           |
| ------------------------------------------- | ----------------------------------------------- |
| GAE check Â₄₀                               | **0.5414869555 = (0.99 × 0.95)^10 = 0.9405^10** |
| clip fraction epoch 1 / epoch 4             | **0 / 0.016%**                                  |
| first val prompt: seq. KL / Â of first byte | **0.288 nats / 2.23**                           |
| final exact match / unsafe                  | **0.150** / 0 (peak 0.241 at step 200)          |
| γ, λ, ε, inner epochs, β_KL                 | 1.0, 0.95, 0.2, 4, 0.05                         |

### 4.4 GRPO (G = 8, 8 prompts/step, 500 steps, KL coef 0.04)

| quantity                                               | value                                  |
| ------------------------------------------------------ | -------------------------------------- |
| zero-advantage groups step 1 / final                   | **0.125 / 0.25**                       |
| best Â in group 1, step 1                              | **1.290728** (3 of 8 correct, p = 3/8) |
| final pass rate / unsafe                               | **0.301** / 0                          |
| at 500 steps: GRPO-verifier / GRPO-RM / PPO / DPO(0.1) | 0.301 / 0.333 / 0.150 / 0.079          |
| reward hacking: train RM score verifier-run / RM-run   | 0.82 / 0.93                            |
| train verifier reward verifier-run / RM-run            | 0.491 / 0.453                          |

---

## 2. Formula sheet

**RoPE.** $\mathrm{RoPE}(q,m)_j = \tilde q_j e^{im\theta_j}$, $\tilde q_j = q_{2j} + i q_{2j+1}$, $\theta_j = 10000^{-2j/d_h}$.
$\langle \mathrm{RoPE}(q,m), \mathrm{RoPE}(k,n)\rangle = \mathrm{Re}\sum_j \tilde q_j \bar{\tilde k}_j e^{i(m-n)\theta_j}$ → depends only on m − n.

**Attention logits.** $QK^\top/\sqrt{d_h}$, with $d_h = 384/6 = 64$.

**bpb.** $\text{bpb} = \text{NLL}_\text{nats}/\ln 2$. Uniform over 256 values gives 8 bpb.

**Initial CE.** ≈ ln V. With head std s: $\ln V + \sigma^2/2$, $\sigma^2 = s^2 d$.

**Top-p.** Keep rank i iff $\sum_{j<i} p_{(j)} < p$.

**LoRA.** $h = W_0 x + \frac{\alpha}{r} BAx$, B = 0 at init, $\|\Delta W\| \propto \alpha/\sqrt r$ at fixed α.

**DoRA.** $W' = m \odot \frac{V}{\|V\|_c}$, $V = W_0 + \frac{\alpha}{r}BA$, $m^{(0)} = \|W_0\|_c$.
$\partial L/\partial m_i = \sum_j G_{ij} V_{ij}/\|V_{i,:}\|$: m sees the gradient projected onto the unit direction.

**NF4.** Block 64, absmax scale (fp32), 16 levels.

- Memory: $n/2 + 4n/64$ bytes, i.e. 4.5 bits per weight.

**ZOH.**

- $\bar A = e^{\Delta A}$, $\bar B = (\Delta A)^{-1}(e^{\Delta A} - I)\Delta B = \varphi_1(\Delta A)\Delta B$, with $\varphi_1(z) = (e^z - 1)/z$.
- Limit as A → 0: $\bar B \to \Delta B$.
- Small \|z\| (< 1e-3): Taylor series $1 + z/2 + z^2/6 + z^3/24$.

**S4D-Lin.** $A_n = -\tfrac12 + i\pi n$, $B_n = 1$, so $|\bar A_n| = e^{-\Delta/2}$. Δ is log-uniform on [1e-3, 1e-1].

**Kernel.** $\bar K_t = \sum_n C_n \bar A_n^t \bar B_n$, and $y_t = \mathrm{Re}\sum_{s\le t} \bar K_{t-s} x_s$.

**Scan operator.** $(a_1,b_1)\circ(a_2,b_2) = (a_1a_2,\ a_2b_1 + b_2)$, which is associative.

**Selective element.** $a_t = e^{\Delta_t A}$, $b_t = \Delta_t\varphi_1(\Delta_t A)B_t x_t$, with $\Delta_t = \mathrm{softplus}(W_\Delta x_t + \Delta_\text{raw})$.

**Attention memory.** $4hL^2$ bytes (fp32).

**Bradley–Terry.** $\mathcal L = -\log\sigma(r(x,y_w) - r(x,y_l))$, which is **ln 2** at r ≡ 0.

**KL-regularised optimum.** $\pi^* = \pi_\text{ref}\, e^{r/\beta}/Z(x)$, so $r = \beta\log\frac{\pi^*}{\pi_\text{ref}} + \beta\log Z(x)$.

**DPO.** $\mathcal L = -\log\sigma\big(\beta\log\frac{\pi_\theta(y_w)}{\pi_\text{ref}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_\text{ref}(y_l)}\big)$. Z cancels in the difference.

**PPO reward.** $r_t = -\beta_{KL}\log\frac{\pi_\theta}{\pi_\text{ref}} + \mathbb 1[t=T]\, r_\psi$.

**TD / GAE.** $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$, $\hat A_t = \sum_l (\gamma\lambda)^l\delta_{t+l}$.

**Clipped surrogate.** $L^\text{CLIP} = \mathbb E[\min(\rho\hat A, \mathrm{clip}(\rho, 1\pm\epsilon)\hat A)]$, with $\rho = \pi_\theta/\pi_{\theta_\text{old}}$.

**GRPO.**

- Advantage: $\hat A_i = (r_i - \text{mean})/(\text{std} + 10^{-4})$.
- KL term: $k_3 = \rho - \log\rho - 1$, with $\rho = \pi_\text{ref}/\pi_\theta$.
- Binary rewards with k of G correct, p = k/G: $\hat A \approx \sqrt{(1-p)/p}$, at most $\sqrt{G-1}$.

**Verifier.** R = +1 if the normalised y equals the gold command; −1 if it contains any unsafe pattern (this dominates); 0 otherwise.

---

## 3. "Why" questions: short answers to have ready

**Phase 1**

1. **Why is the trace RoPE-invariant but (17,3) not?** Diagonal entries pair q and k at the same position, so both are rotated by the same angle and the rotation cancels. (17,3) has offset 14, so it keeps $e^{14i\theta_j}$.
2. **What sets the floor of the RoPE check?** Machine precision: rounding of the angles mθ_j and of the dot product. The float32/float64 floors differ by about 4×10⁸, roughly the ratio of machine epsilons.
3. **Why does the initial loss "have to be" ln 256?** Near-zero logits give a uniform softmax over 256 bytes, so the cross-entropy is −log(1/256).
4. **Why is it 5.83 here and not 5.545?** The head is N(0, 0.02²), not zero. The log-partition term adds σ²/2 ≈ 0.077 (giving 5.607 vs a predicted 5.622), and the target-logit term is a single-draw fluctuation (+0.22) that doesn't average out, because a few byte values (E0, A4, A5) dominate the batch.
5. **Why not a zero head?** Bytes absent from training would get identical rows, hence identical gradients forever. The frozen model could then never separate them in Phase 2. With the zero head, every LoRA rank stalled at 6.36 bpb.
6. **Why are lead bytes easier than continuation bytes?** For Devanagari the lead byte is almost always E0 and the first continuation byte is A4 or A5, so the real uncertainty is in the **last** byte (the aksara identity).
7. **Why does absolute PE break at 512 while RoPE degrades gently?** Positions ≥ 256 reuse tiled rows that encode a different position. RoPE only sees new, larger relative offsets.
8. **Why is no extension of a learned table principled?** Rows beyond 255 never got a gradient, so anything you put there is untrained.

**1.3**

9. **The RoPE + cache pitfall?** The new query must be rotated at its **absolute** position t, not at 0. Keys are stored after rotation.
10. **Cost per step?** Full recomputation O(t·d² + t²·d) vs cached O(d² + t·d).
11. **Why ~1× on the GPU?** A small model with ≤144 tokens is launch-latency bound, and the cached path adds small kernels (concatenation, mask). The CPU shows the arithmetic saving.
12. **Why nucleus = 1?** The prompt ends on a whole codepoint, so the next byte is a lead byte, E0, with more than 90% probability.
13. **Why choose an aligned prompt?** A prompt cut mid-codepoint forces orphaned continuation bytes, making UTF-8 validity a property of the prompt rather than the model.

**Phase 2**

14. **Why B = 0?** The adapter is a no-op at step 0, so you start exactly at the pretrained model. A must be random so that ∇_B ≠ 0; if both were zero, nothing would train.
15. **What breaks if both A and B are random?** A random ΔW (growing with α/r) perturbs the model before training, so the step-0 baseline and "adapter off = reference" (needed in 4.2) are lost.
16. **How does the effective update change across r at fixed α?** ‖ΔW‖ ∝ α/√r, so higher r takes smaller effective steps. This is the motivation for rsLoRA. It's why r = 16 does worse than r = 8 here.
17. **What would a merge difference of order α or r mean?** The α/r scaling is applied inconsistently (e.g. forgotten in the merge).
18. **Why is LoRA (4.1 bpb) far from full fine-tuning (1.65)?** Adapters on W_q, W_v only reshape the residual stream; the head and MLPs stay Devanagari-tuned.
19. **What does the gradient w.r.t. m see (DoRA)?** The upstream gradient projected on the unit direction V/‖V‖\_c, independent of V's scale.
20. **Why detach ‖V‖\_c?** Otherwise autograd keeps V and the norm's intermediates, an extra full d_out × d_in activation per adapted matrix per layer. Detaching drops a projection term at a negligible accuracy cost.
21. **Why must NF4 contain an exact 0?** Zeros and partial-block padding stay exact, and near-zero weights (the densest region of a Gaussian) aren't pushed to ±the smallest level.
22. **Why 8 positive and 7 negative levels?** It leaves room for an exact zero within 16 levels.
23. **What isn't quantised?** Embeddings, head and norms (fp32), as in QLoRA.

**Phase 3**

24. **ZOH idea.** Hold x constant over [0, Δ] and integrate exactly.
25. **Stable evaluation of B̄.** $e^z - 1$ cancels catastrophically for small z, so use the Taylor series below \|z\| = 1e-3. No matrix exponential is used (A is diagonal → elementwise).
26. **Why can no state exceed 0.9999?** $|\bar A| = e^{-\Delta/2}$ and Δ ≥ 1e-3, so the maximum is 0.9995.
27. **Why is the operator associative?** Both bracketings give $(a_1a_2a_3,\ a_2a_3b_1 + a_3b_2 + b_3)$, using commutativity of the a's.
28. **Why O(log L) depth?** Hillis–Steele: round r combines t with t − 2^r, so 14 rounds for 16000. No Python loop over t.
29. **The memory gap (scan vs FFT).** The scan materialises L×H×N complex tensors in every doubling round. The FFT builds the L×H×N kernel once, reduces it to L×H, and then holds only L×H spectra.
30. **Why does the FFT view vanish with selection?** The weight from s to t becomes $C_t(\prod \bar A_r)\bar B_s$, which depends on s and t separately. The operator is no longer Toeplitz, so there is no single kernel to convolve.
31. **Why does the scan still work?** It only needs associativity; the elements can vary with t.
32. **How were the parameter budgets matched exactly?** W_Δ is low-rank H → N → H, so the selective mixer has 2N + H + 2HN + 2HN + H = 2N + 2H + 4HN, the same as LTI (2N + 4HN + 2H).
33. **Why is the Δ mean ratio ≈ 1 when selection is active?** Block 1 sees x_t through a pointwise lift, so Δ_t ≈ an affine function of the signed amplitude. Its swings average out over a zero-mean waveform. The **std ratio of 15.5** shows Δ reacts to speech.
34. **What would a ratio near 1 have implied?** Taken alone, that Δ ignores the input and the block is effectively LTI.
35. **Why pool after block 1?** It's allowed (only a front end _before_ the first SSM is forbidden) and makes 4 blocks affordable at 16 kHz.

**Phase 4**

36. **Why a held-out split?** Only 672 prompts exist; independent sampling put 365 of 369 distinct validation prompts in training.
37. **Why one-epoch SFT?** A converged SFT gave identical samples in every GRPO group, so all advantages were 0 and RL had nothing to do.
38. **Why is the RM's first loss ln 2?** The zero-init reward head makes every margin 0, so −log σ(0) = ln 2.
39. **Hardest mutation?** M2, path substitution. The command is well-formed and differs from the gold in one name, so the RM must copy-check against the prompt. M1 and M4 are visible from the completion alone.
40. **Why does Z(x) cancel in DPO?** It depends only on x, and Bradley–Terry uses reward differences for the same x.
41. **How is π_ref obtained without a second model?** Disable the LoRA adapters (`AdapterSwitch` → base forward). The gap to SFT is exactly 0 because B = 0.
42. **Why is the DPO step-0 loss ln 2?** π_θ = π_ref, so both log-ratios are 0 and the loss is −log σ(0).
43. **Why does DPO lower exact match?** The loss rewards only the chosen-minus-rejected gap. It can widen that gap by lowering the chosen likelihood too (likelihood displacement), and greedy decoding pays for it. Larger β means less KL and less damage.
44. **Why use the exact per-step KL estimator?** It has the same expectation as the log-ratio estimate but every term is ≥ 0, with lower variance. The single-sample estimate went negative.
45. **Denominator of ρ_t: π_old or π_ref?** **π_old.** It sampled the data, so the importance weight must use it. π_ref only anchors the policy via the KL penalty.
46. **Why is the clip fraction 0 in inner epoch 1?** θ = θ_old there, so ρ = 1 exactly.
47. **GAE check value?** $\hat A_{40} = (\gamma\lambda)^{10}$ with γλ = 0.9405 → 0.5415.
48. **Why whiten advantages and stop the critic's gradient?** RM returns are ±10. A value loss sharing the LoRA weights dominated them, and PPO diverged (KL of 175 nats).
49. **What two components does GRPO remove?** (1) The critic, replaced by the group mean/std baseline. (2) GAE and per-token reward shaping, replaced by one sequence-level Â on every token, with KL moved into the loss as k₃.
50. **Why do zero-advantage groups give no gradient?** All rewards are equal, so r_i − mean = 0 for every completion.
51. **Why is no RM-run group ever zero?** The RM's rewards are continuous.
52. **Reward hacking result?** A small proxy gap: the RM-trained run had a higher RM score (0.93 vs 0.82) but a slightly lower true reward on training batches (0.45 vs 0.49). Held-out it was no worse. The RM is 95% accurate and the policy is KL-anchored, so there was little pressure (Goodhart's law predicts the gap grows with optimisation).
53. **Why aren't mean RM scores comparable across runs?** Bradley–Terry only fixes within-pair differences, so the absolute level is arbitrary.

---

## 4. Implementation details you might be asked about

- **Byte layout (CLI).** `prompt + "\n" + completion + NUL(0)`, max length 128. The loss mask is on the completion bytes, END included.
- **The RM reads at** the last completion byte (the END marker).
- **KV cache.** It stores keys **after** RoPE, and attention runs over the cache with the causal mask.
- **The NF4 code** is derived with `torch.special.ndtri` (inverse normal CDF), not tabulated.
- **Scan.** Hillis–Steele with `torch.cat` per round, run on GPU. The selective scan is chunked (1000 steps) with `torch.utils.checkpoint`, and the state is carried across chunks.
- **3.1 is layer 1.** The 3.1 layer **is** block 1 of the classifier (seed 2026 + i for block i), and an assertion checks this.
- **Zero-initialised pieces** (so that each starts exactly at its baseline):
  - LoRA B → adapter is a no-op;
  - RM head → ln 2;
  - value head output → V ≡ 0;
  - up-projection of W_Δ → Δ starts at the LTI prior.
- **GRPO KL** uses k₃ = ρ − log ρ − 1 with $ρ = π_{ref}/π_θ$.
- **GRPO is on-policy.** There is one update per fresh batch, so ρ = 1 and no clip is needed.
- **Speech segment** detection: 20 ms (320-sample) envelope, threshold 10% of the peak. The leading silence must be ≥ 100 ms. The "stop" clip used is test index 3261 (speech 493–859 ms).
- **Checkpointing and resume.** A trainer refuses to resume if its hyperparameters differ.

---

## 5. Traps (common wrong answers)

| question                         | wrong         | right                                       |
| -------------------------------- | ------------- | ------------------------------------------- |
| RoPE is applied to …             | Q, K and V    | **Q and K only**                            |
| invariant logit                  | (17,3)        | **the trace**                               |
| PPO ratio denominator            | π_ref         | **π_θold**                                  |
| DPO step-0 loss                  | 0             | **ln 2 ≈ 0.6931**                           |
| RM step-0 loss                   | 0 or 0.5      | **ln 2**                                    |
| initial LM loss                  | log₂ 256 = 8  | **ln 256 ≈ 5.545** (8 is in bits)           |
| uniform bpb                      | 5.545         | **8**                                       |
| ZOH limit A→0                    | B̄ → B         | **B̄ → ΔB**                                  |
| LoRA init                        | A = 0         | **B = 0**, A random                         |
| higher r at fixed α              | larger update | **smaller effective update (∝ α/√r)**       |
| NF4 levels                       | 8 + 8         | **8 positive + 7 negative + exact 0**       |
| NF4 block size                   | 32            | **64**                                      |
| scan rounds at 16000             | 16000 or 15   | **14**                                      |
| FFT with selective SSM           | still works   | **no** (not Toeplitz); the scan still works |
| clip fraction in epoch 1         | ε             | **0** (ρ = 1)                               |
| GRPO advantage of a lone success | 1             | **√(G−1) = √7 ≈ 2.646**                     |
| attention memory scaling         | O(L)          | **O(L²)**: 4hL² bytes                       |

---

## 6. Practice fill-in-the-blanks (answers at the end)

1. The Phase-1 model has \_\_\_\_ parameters.
2. Each Devanagari codepoint takes \_\_\_\_ UTF-8 bytes; the lead byte is almost always \_\_\_\_.
3. The fraction of continuation bytes in the training split is \_\_\_\_.
4. Only \_\_\_\_ of 256 byte values occur in Sanskrit training text.
5. Under RoPE, the inner product depends on m and n only through \_\_\_\_.
6. The loss at initialisation must be \_\_\_\_ (to 3 dp).
7. Bits per byte = mean NLL in nats divided by \_\_\_\_.
8. The final validation bpb of the RoPE model is \_\_\_\_; of the absolute-PE model, \_\_\_\_.
9. At L = 1024, test bpb is \_\_\_\_ for RoPE and \_\_\_\_ for absolute PE.
10. In the KV cache, new queries are rotated at position \_\_\_\_, not 0.
11. The top-p = 0.9 nucleus at the first step contains \_\_\_\_ byte(s).
12. \_\_\_\_ of the 4 sampled strings decode strictly as UTF-8.
13. LoRA rank 4 on W_q and W_v gives \_\_\_\_ trainable parameters.
14. In LoRA, \_\_\_\_ is initialised to zero so the adapter starts as a no-op.
15. At fixed α, ‖ΔW‖ scales as α / \_\_\_\_.
16. After 100 steps, ‖ΔW‖\_F of the final W_q is \_\_\_\_.
17. Full fine-tuning reaches \_\_\_\_ English bpb.
18. DoRA initialises m to \_\_\_\_.
19. DoRA adds \_\_\_\_ trainable parameters over LoRA at r = 4.
20. NF4 uses blocks of \_\_\_\_ weights with \_\_\_\_ scaling.
21. NF4 has \_\_\_\_ positive levels, \_\_\_\_ negative levels and an exact \_\_\_\_.
22. The final W_q has \_\_\_\_ quantisation blocks.
23. NF4 changes Sanskrit bpb from \_\_\_\_ to \_\_\_\_.
24. ZOH gives Ā = \_\_\_\_ and B̄ → \_\_\_\_ as A → 0.
25. φ₁(z) = \_\_\_\_; it is evaluated by a Taylor series when \|z\| < \_\_\_\_.
26. For S4D-Lin, \|Ā_n\| = \_\_\_\_, so no state exceeds \_\_\_\_.
27. max_n Ā_nn for A = diag(−1..−16), Δ = 0.01 equals \_\_\_\_.
28. Channel 0's kernel horizon is \_\_\_\_ samples ≈ \_\_\_\_ ms.
29. The scan operator is (a₁,b₁)∘(a₂,b₂) = \_\_\_\_.
30. The parallel scan at L = 16000 needs \_\_\_\_ rounds.
31. The L = 16000, 4-head fp32 score matrix is \_\_\_\_ GB.
32. Peak-memory log-log slopes: SSM \_\_\_\_, attention \_\_\_\_.
33. Attention first runs out of memory at L = \_\_\_\_.
34. Test accuracy: LTI \_\_\_\_, selective \_\_\_\_, with \_\_\_\_ parameters each.
35. The mean-Δ speech/silence ratio is \_\_\_\_, but the std ratio is \_\_\_\_.
36. The CLI prompt space has \_\_\_\_ prompts; \_\_\_\_ train and \_\_\_\_ validation prompts are distinct.
37. SFT runs \_\_\_\_ steps (= \_\_\_\_ epoch at batch 64).
38. The masked fraction 0.8545 equals 1 − (\_\_\_\_ + 1)/128.
39. SFT validation exact match is \_\_\_\_.
40. The RM's held-out pairwise accuracy is \_\_\_\_; the hardest operator is \_\_\_\_ (\_\_\_\_).
41. In DPO, the term \_\_\_\_ cancels under a pairwise comparison.
42. DPO uses LoRA rank \_\_\_\_ on \_\_\_\_; π_ref is obtained by \_\_\_\_.
43. As β increases from 0.05 to 0.5, DPO's sequence KL falls from \_\_\_\_ to \_\_\_\_ nats.
44. In PPO the ratio's denominator is \_\_\_\_.
45. Â₄₀ in the GAE check equals \_\_\_\_ = \_\_\_\_.
46. The PPO clip fraction in inner epoch 1 is \_\_\_\_ because \_\_\_\_.
47. PPO runs \_\_\_\_ rollouts × \_\_\_\_ inner epochs = \_\_\_\_ gradient steps.
48. GRPO replaces the critic with \_\_\_\_ and GAE with \_\_\_\_.
49. Zero-advantage group fraction: \_\_\_\_ at step 1, \_\_\_\_ at the end.
50. The best advantage in group 1 at step 1 is \_\_\_\_, meaning \_\_\_\_ of 8 were correct.
51. GRPO's final pass rate is \_\_\_\_.
52. The verifier returns \_\_\_\_ if an unsafe pattern is present, and this case \_\_\_\_.

### Answers

1. 10,818,432
2. 3; E0
3. 0.6392
4. 106
5. m − n
6. ln 256 ≈ 5.545
7. ln 2
8. 0.784; 0.838
9. 1.051; 2.857
10. its absolute position (t)
11. 1
12. 2
13. 36,864
14. B
15. √r
16. 2.488
17. 1.653
18. ‖W₀‖\_c (column / output-unit norms)
19. 4,608
20. 64; absmax
21. 8; 7; zero
22. 2,304
23. 0.784; 0.797
24. e^{ΔA}; ΔB
25. (e^z − 1)/z; 1e-3
26. e^{−Δ/2}; 0.9995 (so none > 0.9999)
27. e^{−0.01} = 0.9900498337
28. 4796; 300
29. (a₁a₂, a₂b₁ + b₂)
30. 14
31. 4.096
32. 0.94; 1.83
33. 64,000
34. 0.846; 0.861; 35,082
35. 0.9997; 15.5
36. 672; 536; 126
37. 125; 1
38. 17.62
39. 0.192
40. 0.954; M2; path substitution
41. β log Z(x)
42. 8; W_q and W_v; disabling (bypassing) the adapters
43. 7.26; 2.93
44. π_θold
45. (γλ)^10; 0.5415
46. 0; θ = θ_old so ρ = 1
47. 125; 4; 500
48. the group mean/std baseline; a sequence-level advantage on every token (KL moved into the loss)
49. 0.125; 0.25
50. 1.2907; 3
51. 0.301
52. −1; dominates (overrides +1)
