# Duet: Coordinating Pretrained Language Models for Joint Generation of Melody and Harmony

Code for the paper by Xinyue Li, Gus Xia and Ziyu Wang.
Demos: <https://xinyueli2896.github.io/duet_demo/>

Duet composes two pretrained autoregressive music models into one Transformer
that generates a melody and its chords together, frame by frame. Each layer
keeps a copy of the pretrained block per stream, lets the streams read each
other through gated cross-stream attention, routes both over a shared pool of
experts with stream-specific routers, and resolves each frame's two
components jointly with draft-and-denoise decoding.

This repository contains exactly what the paper's evaluation needs: data
preparation, training of the five in-house systems, generation for all seven
systems, and the scripts that produce Table 1, Figure 2 and Figure 3.

## Repository layout

```
duet/            model, data, generation and evaluation code (every command runs from here)
  figures/       plotting scripts for the listening test
scripts/         one script per stage; these are the entry points
  external/      the two external baselines (AMT, Whole-Song Gen)
slurm/run.sbatch run any stage under SLURM
third_party/     the seven files of our transformers fork (MoE RoFormer), Apache-2.0
```

Data, checkpoints and outputs are written under `duet/` (`data/`, `ckpt/`,
`input/`, `temp/`, `results/`, `figures/`) and are not tracked.

## Setup

```bash
conda create -n duet python=3.11 && conda activate duet
pip install -r requirements.txt
bash scripts/setup_transformers.sh
```

The MoE models import a fork of HuggingFace transformers 4.49.0 that differs
from the release in seven files. `setup_transformers.sh` downloads the
official 4.49.0 wheel, applies `third_party/transformers_roformer_overlay`,
and places the result in `duet/transformers_roformer_moe/src`, which every
script puts first on `PYTHONPATH`. With MoE disabled the fork's RoFormer is
identical to upstream, so the single-stream models use the same package.

## The seven systems

| Paper row | Script name | Output id | What it is | Decoding |
|---|---|---|---|---|
| Duet (ours) | `duet` | `A3ctcaT` | backbone copied into two streams, 4 shared experts (top-2), draft tokens | draft-and-denoise, leader alternating per frame, T=1 |
| Duet w/o MoE (dense) | `dense` | `D1` | same, one dense feed-forward block of width 6144 | as Duet |
| Duet w/o draft tokens | `no_draft` | `A1` | same attention and experts, no draft tokens | autoregressive, T=1 |
| Cross-attention only (rebuttal, not in the paper) | `xattn_only` | `C1` | `no_draft` without the experts: the backbone's own feed-forward, so the only addition is the gated cross-stream attention | autoregressive, T=1 |
| Single-stream (scratch) | `ss_scratch` | `S-scratch` | backbone architecture on the merged sequence, random init | autoregressive, T=1 |
| Single-stream (finetuned) | `ss_finetuned` | `S1` | the backbone finetuned on the merged sequence | autoregressive, T=1 |
| Whole-Song Gen | `wholesong` | `WSfv4` | Wang et al., ICLR 2024 | its own sampler |
| AMT | `amt` | `AMT` | Thickstun et al., TMLR 2024, `music-medium-800k` | top-p 0.98 |

Every system continues the same prompts: the first 80 frames (five bars of
sixteenth notes) of each of 92 held-out POP909 songs, to 416 frames in total,
three samples per song. The output ids are the folder names under
`duet/temp/E1/` and the keys the tables and figures use.

## Reproduce the results from released checkpoints

Checkpoints and prepared data are hosted on Hugging Face in the same layout
as `duet/`:

```
ckpt/cp_transformer_v0.42_size1_batch_48_schedule.epoch.00.fin.ckpt   pretrained backbone
ckpt/{duet,dense,no_draft,ss_finetuned,ss_scratch}/<file>.ckpt         the five in-house systems
input/heldout_v5/{melody,chord}/, input/heldout_v5/prompt_crops.tsv    held-out prompts
data/pop909_{melody,chord}_cp4_v2.*, data/pop909_melchord_tagged_cp16_v2.*   training tensors
```

```bash
HF_REPO=<owner>/<repo> bash scripts/download.sh

# in-house systems (one GPU each; run them in parallel with CUDA_VISIBLE_DEVICES)
for s in duet dense no_draft ss_finetuned ss_scratch; do bash scripts/generate.sh $s; done

# external baselines (each sets up its own repository and environment once)
bash scripts/external/amt.sh setup && bash scripts/external/amt.sh generate
bash scripts/external/wholesong.sh setup
POP909_RAW=/path/to/POP909-Dataset/POP909 bash scripts/external/wholesong.sh generate

# Table 1, Figure 2 and the per-metric significance table
bash scripts/evaluate.sh

# Figure 3, from the listening-test export
RATINGS=/path/to/ratings.csv bash scripts/subjective.sh
```

`evaluate.sh` scores every system that is complete and skips the rest, so it
can be run after any subset of the generation steps. Generation for the
single-stream baselines needs a CUDA GPU; training, Duet generation and all
scoring also run on CPU, slowly.

## Train from scratch

Clone <https://github.com/music-x-lab/POP909-Dataset> and download the
pretrained backbone (`HF_REPO=... bash scripts/download.sh 'ckpt/cp_transformer_*'`).

```bash
export POP909_RAW=/path/to/POP909-Dataset/POP909
bash scripts/prepare_data.sh train     # training tensors
bash scripts/prepare_data.sh eval      # held-out prompts (reads the training manifest)

bash scripts/train.sh duet             # also: dense, no_draft, ss_finetuned, ss_scratch
CKPT=ckpt/<run dir> bash scripts/generate.sh duet
```

`train.sh` uses every GPU in `CUDA_VISIBLE_DEVICES` and resumes from the run's
`last.ckpt` when it is re-run. The recipes of the paper's runs:

| System | Data | Steps | Per-GPU batch | Notes |
|---|---|---|---|---|
| Duet | `pop909_{melody,chord}_cp4_v2` | 50k | 4 | 2 GPUs, lr 7e-5, one-cycle; experts and attention copied from the backbone, cross-stream gates start closed (bias -10) |
| dense | same | 100k | 4 | `--moe_num_experts 1 --moe_intermediate_size 6144` |
| w/o draft tokens | same | 50k | 4 | |
| SS finetuned | `pop909_melchord_tagged_cp16_v2` | see note | | global batch 36 |
| SS scratch | same | see note | 12 | `--from_scratch`, global batch 12 |

The exact schedule of each released checkpoint is stored in its
`hyper_parameters`. With a different GPU count the learning rate is scaled
as in the table's runs (`MAX_LR` overrides it).

## Variant: drafts from a stale snapshot

`train.sh duet_stale` trains Duet with one change in how the draft tokens
are filled during training. In the paper's Duet, half of the slots are
filled with the live model's query-head argmax. In `duet_stale`, both the
melody and the chord slot of every item get a draft. The draft is sampled
from the AR head the way the decode samples (`local_sampling`,
temperature 1). It comes from a frozen copy of the model that is
refreshed from the live weights every `STALE_EVERY` steps (default
1000). There are no drafts before the first refresh. The masking
schedule (`k`) is unchanged, so a masked slot stays masked. The copy
costs one more model's weights in GPU memory. Scoring treats it like
Duet (`generate.sh duet_stale`, output id `A3stale`), and it starts from
Duet's init. Its decode has no leader (`A3_SCHEDULE=joint`): one forward
drafts both streams from their AR heads, both drafts are written into
the draft tokens, and one more forward reads both refined frames out.

## Improving Duet's co-generation

Duet's generations fall short of its own ablations and of the finetuned
single-stream model, and they lose on every rhythm row (harmonic rhythm,
onset grid, duration). Three things in the code bear on it:

- **A draft token never sees the previous frame.** A query slot for
  frame t reads clean history through t-2 (`_build_masks`). The AR
  heads, which write the drafts, see t-1, and so do both ablations. But
  every committed frame is read out of a slot. Whether a note was just
  struck or is still sounding is exactly what onset and duration
  statistics measure.
- **The decode reads the slots in a state training barely visits.** In
  the leaderless joint decode, both draft tokens hold AR samples tagged
  k=0. The paper's training puts a draft in a slot a quarter of the time
  (a coin at rate k/K masks half of them), and that draft is a
  query-head argmax rather than an AR sample.
- **Best-val scores both slots masked**, a state no decode reads from.

Every variant below decodes without a leader: one forward drafts both
streams from their AR heads, both drafts go into the draft tokens, and
one more forward reads both refined frames out (`A3_SCHEDULE=joint`).

| Script name | Output id | What changes |
|---|---|---|
| `duet_joint` | `A3jt` | the paper's duet checkpoint, joint decode |
| `duet_jointmix` | `A3jm` | as `duet_joint`, each stream sampled from the product of its refined distribution and its own AR head's (`A3_JOINT_MIX=0.5`, geo), so both see frame t-1 |
| `duet_k0` | `A3K0` | AR heads only, draft tokens unused (control) |
| `duet_bestar` | `A3ar` | `duet_joint` on `<run>/best_ar/`, the weights best on the clean-row loss |
| `duet_prev` | `A3f` | retrain: paper recipe + `--slot_sees_prev_frame` |
| `duet_v2` | `A3v2` | retrain for the joint decode: `--slot_sees_prev_frame`; both slots drafted every pair, from the AR heads the way the decode samples (`--self_cond_prob 1 --sc_ar_frac 1 --sc_ar_free_run --sc_draft_temp 1`), tagged k=0 and scored (`--draft_k0`); validation in the same state (`--sc_val`) |
| `duet_v2c48` | `A3v2c48` | `duet_v2` with the chord stream on program 48, the single-stream models' tag (`prepare_data.sh chord48`, task `melchord_nottingham_c48`); the same notes, only the program token differs |
| `duet_v3` | `A3v3` | retrain so the leaderless refine has something to learn: `--slot_sees_prev_frame`; an unmasked draft token always holds an AR-sampled draft, never the true frame (`--self_cond_prob 1 --sc_ar_frac 1 --sc_ar_free_run --sc_draft_temp 1`); one commitment level for both slots, masked only at k=K (`--sym_k --sc_k_consistent`); 8 query pairs per sequence (`--query_pairs 8`; both losses are token means, so this lowers the query term's variance without changing its weight against the AR loss); validation on drafts (`--sc_val`) |
| `duet_v3r` | `A3v3r` | `duet_v3` + `--residual_refine`: each draft token outputs its stream's AR-head context for the same frame plus a zero-initialised correction read off the slot, so the leaderless refine starts exactly at AR-heads-only and moves away only where reading the partner's draft lowers the loss; the AR context is detached there, so the query loss never trains the AR rows and the AR/query balance stays as in `duet_v3` |
| `duet_v3h` | `A3v3h` | `duet_v3` + `--hold_tokens 4`: every frame of both streams starts with up to 4 held notes (pitches still sounding from an earlier onset, ids 3200+pitch), so a held chord is visible on every frame -- including to the partner's draft token -- not only on the frame it starts. Built from the `.pt` onsets on the fly, never scored, forced as each frame's prefix at decode; the midi writer skips them |
| `duet_v3o` | `A3v3o` | `duet_v3` + `--query_onset_weight 4`: the 8 training query frames are drawn with weight 1 + 4 x (share of batch items with a note starting there in either stream) instead of uniformly, so fewer go to frames where both streams' target is just EOS. Training-side only; validation and the decode are unchanged |
| `duet_jf` | `A3jf` | `duet_v3` + `--joint_frame s1`: frame t of both streams comes out of ONE local decoder pass, `[melody row, chord row, merged notes]`, where both rows see both streams through t-1 (no leader) and each note carries its stream's program and token type. The pretrained local decoder learned harmony on merged frames; split into two per-stream decoders, the Duet had to relearn it through the cross-stream gates. Notes in the corpus order (velocity, program, pitch, duration), the order the backbone and S1 trained on. The streams must be on different programs, so Nottingham trains on the program-48 chord tensor (`_c48` task); the decode draws each frame jointly, then refines it once through the draft tokens |
| `duet_jfr` | `A3jfr` | `duet_jf` with a fresh random note order inside every training frame (`--joint_frame random`): any-order, so no stream is ever sampled first by construction |
| `duet_jfm` | `A3jfm` | `duet_v3` + `--joint_frame masked`: the joint head without any order. Frame t is a fixed grid of 4 note slots per stream (the stream's program, then a pitch-duration or EOS for "no note"; notes lowest first), and the local decoder attends both ways over `[melody row, chord row, slots]`. Training masks a uniform 1 to 8 of the slots per frame and scores those; the decode starts all masked and unmasks over `A3_MASK_STEPS` rounds (default 4, cosine schedule), most confident first with a fading Gumbel draw. The model picks the order across both streams frame by frame, and several notes land per round, unlike `duet_jfr`'s one note at a time |
| `duet_v3g` | `A3v3g` | `duet_v3` + `--partner_drop_prob 0.1`: each training item loses the other stream with prob 0.1 -- every cross-stream gate in every layer scaled to 0, in all of the step's forwards -- so the same weights also learn each stream alone. Decoded without guidance, which isolates the dropout's own effect |
| `duet_jfmg` | `A3jfmg` | `duet_jfm` + `--partner_drop_prob 0.1` |
| `duet_v3g15`, `duet_v3g2` | `A3v3g15`, `A3v3g2` | `duet_v3g`'s checkpoint with partner guidance (`A3_PARTNER_CFG` = 1.5, 2): every global-stack forward of the joint decode runs twice, as is and with the streams cut off from each other, and each token is drawn from uncond + w (cond - uncond). About twice the decode cost |
| `duet_jfmg15`, `duet_jfmg2` | `A3jfmg15`, `A3jfmg2` | `duet_jfmg`'s checkpoint with partner guidance 1.5 and 2 |
| `duet_jfmg15s8`, `duet_jfmg15rnd`, `duet_jfmg15R2` and their combinations (`s8rnd`, `s8R2`, `rndR2`, `s8rndR2`) | `A3jfmg15` + the same suffix | decode-only sweep of `duet_jfmg15`: `s8` 8 unmasking rounds, one note each (`A3_MASK_STEPS=8`), so no two notes of a frame are sampled independently in the same round; `rnd` a random unmasking order instead of most confident first (`A3_MASK_ORDER=random`, MDLM-style); `R2` 2 refine rounds once the frame is full, each re-masking one whole stream and filling it again given the other, alternating with a random stream first per frame (`A3_MASK_REFINE=2`, block Gibbs, no leader) |
| `duet_jfme` | `A3jfme` | `duet_jfm` + `--jm_edit_prob 0.5`, the masked frame trained to correct itself (SUNDAE-style): a first no-grad pass samples every masked slot, half the masked slots take that sample, and the second pass is scored on every slot -- fill the masked ones, keep or fix the visible ones (`--jm_edit_weight`, default 1). The visible notes are a mix of real notes and the model's own plausible mistakes it cannot tell apart, so it learns to judge each in context. The decode may edit visible notes in the middle unmasking rounds (argmax beats the current note by `A3_MASK_EDIT_MARGIN` nats, default 1, at most a quarter of the slots per round), then runs 2 edit-only rounds (`A3_MASK_REFINE=2 A3_MASK_REFINE_MODE=edit`). Logged: `train_jm_fix_acc` (wrong visible notes fixed), `train_jm_keep_acc` (right ones kept) |
| `duet_jfmeg` | `A3jfmeg` | `duet_jfme` + `--partner_drop_prob 0.1` |
| `duet_jfms` | `A3jfms` | separable masked frame: `duet_jfm` + `--partner_drop_prob 0.25 --jm_separable 1`. On the partner-dropped items the local decoder's attention is block-diagonal too (melody slots read only `[melody row, melody slots]`, chord slots only `[chord row, chord slots]`), so each stream learns its frames with no partner at either level. The rest of the items train the joint frame as `duet_jfm` |
| `duet_jfms15`, `duet_jfmssolo` | `A3jfms15`, `A3jfmssolo` | `duet_jfms`'s checkpoint at guidance 1.5 (the unconditional pass has no partner at either level, so the guidance also amplifies the in-frame harmony), and each stream generated alone (`A3_SOLO=1`: every global forward with the cross-stream gates at 0, every local pass block-masked, each stream's slots on their own unmasking schedule), so each stream follows only its own prompt |
| `duet_diffusion` | `Diffusion` | masked frame as proper discrete diffusion: `duet_jfm` + `--jm_diffusion 1 --partner_drop_prob 0.1`. Absorbing-state diffusion inside each frame, AR across frames (as BD3-LM, block = frame): per frame t ~ U[0, 1], each pitch-duration slot masked with prob t, the masked slots' CE weighted 1/t over all slots (the NELBO of the linear schedule). `JM_T_MIN` / `JM_T_MAX` clip t for a lower-variance loss |
| `duet_diffusion_cfg15`, `duet_diffusion_cfg15_confident` | `Diffusion_cfg15`, `Diffusion_cfg15_confident` | `duet_diffusion`'s checkpoint decoded by the reverse process (`A3_MASK_ORDER=ancestral`: each masked slot revealed with prob 1/(steps - r), 4 steps) at guidance 1.5, and at 1.5 with MaskGIT's most-confident-first order |
| `duet_diffusion_joint`, `duet_diffusion_joint_cfg15` | `DiffusionJoint`, `DiffusionJoint_cfg15` | `duet_diffusion` + `--global_joint_attn 1`: every global layer attends with one softmax over both streams (per-stream Q/K/V/O kept, as MM-DiT / Mixture-of-Transformers) instead of the gated intra + cross + frame passes, so cross-stream attention is open from the cp init on; partner dropout masks the partner's keys, so dropped items stay exactly single-stream. Decoded like `duet_diffusion`, and at guidance 1.5 |
| `duet_diffusion_gatedjoint`, `duet_diffusion_gatedjoint_cfg15` | `DiffusionGatedJoint`, `DiffusionGatedJoint_cfg15` | `duet_diffusion` + `--global_joint_attn 2`: the joint softmax of `duet_diffusion_joint`, with the paper's cross and frame gates moved inside it as log-biases on the partner's keys (`log sigmoid(gate)`, closed at the -10 init), so each stream starts as its pretrained self and, once a gate opens, the partner's keys compete with its own in one distribution |
| `duet_diffusion_gatedjoint_noquery`, `duet_diffusion_gatedjoint_noquery_cfg15` | `DiffusionGatedJointNoQuery`, `DiffusionGatedJointNoQuery_cfg15` | `duet_diffusion_gatedjoint` + `--no_query 1`: no draft and no query slots. The masked joint frame already fills frame t's melody and chord together by in-frame diffusion, so only the AR rows are trained (no query loss, no self-conditioning draft, one query pair instead of 8) and the decode takes the AR rows' joint draw as final, with no slot refine round: AR across frames, discrete diffusion within a frame, gated attention between the streams |
| `duet_jfmg_gatedjoint`, `duet_jfmg_gatedjoint_cfg15` | `MaskFrameGatedJoint`, `MaskFrameGatedJoint_cfg15` | `duet_diffusion_gatedjoint` without the diffusion schedule: the plain masked frame (`duet_jfmg`) with gated joint attention, EMA, router z-loss and drop-upcycling, decoded most-confident-first. The first POP909 `duet_diffusion_gatedjoint` run is this model: its warm start reset the `jm_diffusion` flag to 0 (fixed since), so rename its run directory to this system's |
| `duet_jfmeg15`, `duet_jfmeg15ne` | `A3jfmeg15`, `A3jfmeg15ne` | `duet_jfmeg`'s checkpoint at guidance 1.5, with edits (as `duet_jfme`) and with edits off and no refine (`A3_MASK_EDIT=0`; the ablation, `duet_jfmg15`'s decode on this checkpoint) |
| `duet_v3rk0` | `A3v3rK0` | `duet_v3r`'s checkpoint, AR heads only (its control) |
| `duet_v3rr3` | `A3v3rr3` | `duet_v3r`'s checkpoint, joint refine repeated 3 rounds |
| `duet_prevmix` | `A3fm` | `duet_prev`'s checkpoint with `duet_jointmix`'s decode |
| `duet_v2mix` | `A3v2m` | `duet_v2`'s checkpoint with `duet_jointmix`'s decode |
| `duet_prevk0` | `A3fK0` | `duet_prev`'s checkpoint, AR heads only (control for `A3f`'s refine pass) |
| `duet_prevr3` | `A3fr3` | `duet_prev`'s checkpoint, joint refine repeated 3 rounds (`A3_JOINT_ROUNDS=3`), each reading the last round's frames |

`duet_stale` (above) is the closest earlier attempt at the joint
regime. It differs from `duet_v2` in the t-1 mask, drafts from a frozen
copy, k tags drawn uniformly with half the drafts masked, and validation
on masked slots.

Two whole-node jobs run them (8 GPUs; `DATASET` defaults to nottingham):

```bash
# decodes of the existing checkpoint, every GPU taking an eighth of the songs
sbatch slurm/infer_duet_variants.sbatch
# the retrains, two GPUs each, then their samples
T=$(sbatch --parsable slurm/train_duet_variants.sbatch)
sbatch --dependency=afterok:$T --export=ALL,SYSTEMS="duet_v2 duet_v2c48 duet_prev" slurm/infer_duet_variants.sbatch
```

With `--export=ALL,DATASET=pop909` the same jobs run on POP909: the
decodes use the released checkpoint and leave out `duet_bestar` (it has
no best_ar/; `CKPT_duet_bestar=<run dir>/best_ar` adds it), and the
retrains are `duet_v2` and `duet_prev`.
`evaluate.sh` scores every variant that is complete. Table 1 and
Figure 2 leave them out; `figures/<tag>_quality_variants.tex` is Table 1
with them added, and `results/<tag>_table_twosided.md` tests each one
against Duet.

## Variant: two different backbones (melody expert + chord expert)

The paper's Duet starts both streams from copies of one pretrained
backbone. `duet_experts` starts each stream from a different model: the
backbone finetuned on melody only (`expert_mel`) and on chords only
(`expert_chord`), both with `ss_finetuned`'s recipe on the duet's own cp4
tensors (cp_transformer's split, so the held-out songs stay unseen).
Everything else is the paper's Duet run, including its drafts
(`SELF_COND_PROB=1.0`), its schedule and its decode (ctc_alt, T=1).

What changes in the model (`--dual_local 1 --stream_ln 1`):

- each stream has its own local model (token embedding, local encoder,
  local decoder, output layer; the chord copies are `*_c`) and its own
  two LayerNorms per global layer (`StreamLayerNorm`), so every tensor of
  a stream comes from that stream's expert;
- the expert pool stays one shared pool with per-stream routers: experts
  0-1 start as the melody expert's FFN, 2-3 as the chord expert's, and a
  learnable router bias (`moe_modality_bias`, `ROUTER_PRIOR`, default 4)
  starts each stream on its own half, so step 0 computes each expert
  exactly and the streams may still learn to share experts.

`duet_experts_frozen` is the same run with both streams' local modules
frozen (`--freeze_local 1`).

```bash
bash scripts/train.sh expert_mel
bash scripts/train.sh expert_chord
bash scripts/train.sh duet_experts            # EXPERT_MEL / EXPERT_CHORD override the expert run dirs
bash scripts/generate.sh duet_experts         # output id A3exp
bash scripts/train.sh duet_experts_a3         # Sep 24 A3 architecture + per-stream local enc/dec, encoder frozen (id A3exp24)
bash scripts/train.sh duet_experts_a3p        # the same + router prior towards each stream's own experts (id A3exp24p; STREAM_LN=1 for per-stream LNs)
bash scripts/evaluate.sh                      # scored as a variant, tested against A3ctcaT
```

## Training everything on one machine

`scripts/train_all.sh` trains all six systems on one multi-GPU machine
without SLURM. Each run gets the GPU count of its paper recipe, so its
learning rate and global batch match the paper. Runs are packed onto the
free GPUs with the longest first. On 8 GPUs, dense, duet, duet_stale and
no_draft start together on two GPUs each. The single-stream runs take the
first GPUs that free up, and dense (100k steps) finishes last.

```bash
DATASET=nottingham NOTTINGHAM_RAW=/path/to/nottingham-dataset/MIDI \
    bash scripts/train_all.sh 2>&1 | tee logs/train_all_nottingham.log
```

It prepares the data first if the tensors are missing, writes one log per
run to `logs/train_<dataset>_<system>.log`, and ends with each run's exit
code. Re-running it resumes. `GPU_IDS`, `SYSTEMS` and `GPUS_<system>`
(for example `GPUS_dense=4`) change the packing.

## The same task on Nottingham

`DATASET=nottingham` runs every in-house system on the Nottingham folk
tunes (<https://github.com/jukedeck/nottingham-dataset>) instead of
POP909. Every stage script reads it, and everything it writes is kept
apart from the POP909 files: `data/nottingham_*`, `input/nottingham_heldout/`,
run directories named with the task `melchord_nottingham`,
`temp/E1_nottingham/`, and `results/E1_nottingham_*`.

```bash
export DATASET=nottingham NOTTINGHAM_RAW=/path/to/nottingham-dataset/MIDI
bash scripts/prepare_data.sh train     # data/nottingham_{melody,chord}_cp4_v2.pt, data/nottingham_melchord_tagged_cp16_v2.pt
bash scripts/prepare_data.sh eval      # input/nottingham_heldout/{melody,chord}/

for s in duet dense no_draft ss_finetuned ss_scratch; do bash scripts/train.sh $s; done
for s in duet dense no_draft ss_finetuned ss_scratch; do bash scripts/generate.sh $s; done
bash scripts/evaluate.sh
```

The recipes are the POP909 ones (same steps, batch sizes and learning
rates). What differs:

- **Corpus.** Melody is each MIDI's first track and chords its second,
  both on program 0 as for POP909's duet streams; the single-stream copy
  re-tags the chords to program 48. The 13 tunes without a chord track
  are dropped, leaving 1,021; the 153 shorter than 384 frames sit
  outside training and validation (`FramedDataset`), leaving 868.
- **Held-out prompts.** Index 0 mod 10 of the training manifest, as for
  POP909. Only tunes in 4/4 or 2/2 are kept, because the scoring and the
  80/416-frame protocol assume 16 frames per bar, and only tunes whose
  crop reaches `GEN_LENGTH`: 49 of the 87 held-out tunes (the other 38
  are in 3/4, 6/8 and similar metres). Each is cropped so its first full downbeat
  is at frame 32; the pickup is found from the chord track, which starts
  on the downbeat. `prompt_crops.tsv` lists every held-out tune, kept or
  dropped and why. Training uses every metre.
- **Checkpoints.** No Nottingham checkpoints are released, so
  `generate.sh` defaults to the run directory `train.sh` wrote for the
  system; pass `CKPT=` for any other.
- **External baselines.** Both run on the same prompts, with the same
  prompt length, continuation length and sample count:
  `DATASET=nottingham bash scripts/external/amt.sh generate` and
  `DATASET=nottingham bash scripts/external/wholesong.sh generate`.
  AMT needs nothing new: the prompts are at 120 BPM, its time base.
  Whole-Song Gen reads songs in its POP909 layout, which
  `build_nottingham_wholesong.py` writes from the staged crops: melody,
  chord symbols named from our chord track (every held-out chord matches
  a template), and a phrase label. Nottingham has no phrase annotation,
  so the label is a heuristic (an optional pickup bar as intro, then
  8-bar phrases lettered by melodic repetition), and it reaches the
  model only through the prompt bars. As for POP909's padded crops, the
  baseline's prompt drops our silent lead-in bars (one for pickup tunes,
  two otherwise) and its output is shifted back by them. Its chords are
  re-voiced into Nottingham's close-position voicing (bass at 36+pc,
  tones stacked on it), which `wholesong_chord_map.py` now fits
  alongside POP909's fixed-octave rendering.
  `evaluate.sh` scores whichever systems are complete.

## Running under SLURM

`slurm/run.sbatch` runs any stage script; resources go on the command line:

```bash
J1=$(sbatch --parsable --gres=gpu:1 --time=12:00:00 slurm/run.sbatch generate.sh duet)
sbatch --dependency=afterok:$J1 slurm/run.sbatch evaluate.sh
```

Environment knobs such as `DATASET` travel with `--export=ALL,...`.

### Running the Nottingham pipeline on SLURM

Two whole-node jobs cover training and the external baselines (they
carry `--account`/`--qos` for our cluster; override on the command
line elsewhere):

```bash
sbatch slurm/train_all_nottingham.sbatch        # every in-house system, scripts/train_all.sh on 8 GPUs
sbatch slurm/infer_external_nottingham.sbatch   # AMT + Whole-Song Gen, 8 slices each
sbatch slurm/infer_nottingham.sbatch            # the six in-house systems, 8 slices each
```

Or stage by stage:

```bash
E=ALL,DATASET=nottingham,NOTTINGHAM_RAW=/path/to/nottingham-dataset/MIDI
P=$(sbatch --parsable --export=$E --cpus-per-task=16 --time=02:00:00 slurm/run.sbatch prepare_data.sh train)
V=$(sbatch --parsable --export=$E --dependency=afterok:$P slurm/run.sbatch prepare_data.sh eval)
V=$(sbatch --parsable --export=$E --dependency=afterok:$V slurm/run.sbatch stage_prompts.sh)  # once, before the parallel generators
for s in duet dense no_draft ss_finetuned ss_scratch; do
    g=1; [[ $s == duet || $s == dense || $s == no_draft ]] && g=2
    T=$(sbatch --parsable --export=$E --dependency=afterok:$P --gres=gpu:$g --time=48:00:00 slurm/run.sbatch train.sh $s)
    G=$(sbatch --parsable --export=$E --dependency=afterok:$T:$V --gres=gpu:1 --time=12:00:00 slurm/run.sbatch generate.sh $s)
    GEN="$GEN:$G"
done
sbatch --export=$E --dependency=afterok$GEN slurm/run.sbatch evaluate.sh
```

## Audio data: MAESTRO v3 (performance MIDI + EnCodec codes)

For the audio-symbolic work, `duet/maestro_paired.py` turns the official
MAESTRO v3 release (WAV + MIDI, 108 GB zip) into an aligned pair. The
Hugging Face `ZzWaang/music-jepa-maestro` set holds log-mel features,
not audio, so the codec cannot read it.

- Symbolic: the MIDI as a note corpus in milliseconds (sustain pedal
  folded into offsets), tokenized at load time exactly as the time-grid
  cp transformer below was pretrained. MAESTRO has no tempo, and nothing
  here uses one.
- Audio: EnCodec 32 kHz (MusicGen's codec), 50 Hz x 4 codebooks, kept as
  one continuous stream.
- One set of files per MAESTRO split under `duet/data/maestro_*`;
  `MaestroPairedDataset` yields aligned crops, symbolic frame s over codec
  frames K*s .. K*s+K-1.

```bash
R=/scratch/$USER/maestro-v3.0.0
J1=$(sbatch --parsable --export=ALL,MAESTRO_ROOT=$R slurm/maestro_download.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --export=ALL,MAESTRO_ROOT=$R slurm/maestro_encode.sbatch)
J3=$(sbatch --parsable --dependency=afterok:$J2 --export=ALL,MAESTRO_ROOT=$R slurm/maestro_pack.sbatch)
```

### A cp backbone on time-based frames

The released backbone is tokenized in beat time (one frame per sixteenth,
read from MIDI ticks), which cannot line up with audio and has no answer
for performance MIDI. `duet/cp_transformer_time.py` is the same
architecture on time-based frames (`duet/preprocess_time_grid.py`):

- A symbolic frame is `FRAME_CODEC` EnCodec frames of 20 ms (default 6 =
  120 ms), so frame s covers codec frames 6s .. 6s+5 exactly. Each note
  carries its onset offset inside the frame, so onsets keep 20 ms
  precision; durations count 20 ms units. `FRAME_CODEC=1` is one frame
  per codec frame.
- A note is two tokens: program x velocity (16 bins) x onset offset, then
  pitch x duration. Notes inside a frame are in time order (offset, then
  pitch).
- Corpora are stored once as notes in milliseconds (memory-mapped, any
  size) and tokenized at load time, so frame size and polyphony are
  training knobs, and training crops get a random time stretch (+-10%)
  on top of pitch shift.
- Validation logs `val_note_loss` (note tokens only) beside `val_loss`;
  checkpoints are selected on it, since empty frames make many targets an
  easy EOS.

Pretrain on performance MIDI (transcribed piano such as Aria-MIDI or
GiantMIDI-Piano, plus MAESTRO's train split); a quantized corpus read in
seconds is metronomic. From release/:

```bash
C="--export=ALL,CORPUS=time_piano,MIDI_DIRS=/data/aria-midi /data/giantmidi,MAESTRO_ROOT=$R"
J1=$(sbatch --parsable "$C" slurm/prep_data.sbatch)
sbatch --dependency=afterok:$J1 "$C" slurm/pretrain_time_stats.sbatch     # read data/time_piano.stats_cp16.json
sbatch --export=ALL,CORPUS=time_piano,FRAME_CODEC=6 slurm/pretrain_time_train.sbatch
sbatch --export=ALL,CORPUS=time_piano,CKPT=ckpt/<run>/last.ckpt slurm/pretrain_time_sample.sbatch
```

### MIDI as RVQ codes, shaped like EnCodec's

`duet/midi_rvq.py` is a residual-VQ autoencoder for piano MIDI that
turns MIDI into what EnCodec 32 kHz turns audio into: 4 codes per 20 ms
frame. MIDI frame f and codec frame f then cover the same 20 ms, so a
transformer can model both streams as parallel codebooks, with no
tokenizer to align.

- Input: an 88-key piano roll at 50 Hz with onset, frame and velocity
  per key (sustain pedal folded into durations; drums dropped).
- Model: dilated conv stack plus a small transformer on each side, no
  downsampling, and EMA residual VQ (k-means init, dead-code restarts)
  with `N_Q` codebooks of `N_CODES` (default 4 x 1024).
- Output: onset and frame logits and 16 velocity bins per key, read
  back into notes.
- Checkpoints are selected on `val_note_f1`: onset within 40 ms, on
  windows of MAESTRO validation. Offset and velocity F1 are logged
  alongside, with codes used per codebook.
- The bar is note F1 well above 0.99. A wrong code in audio is a little
  noise, but in MIDI it is a wrong note.
- Rolls at 20 ms cap what is recoverable: two onsets of one key in the
  same or adjacent frames read as one note. On MAESTRO this is rare.

Corpus. The first codec trains on Aria-MIDI alone: its deduplicated
subset of 371k transcribed solo-piano files, in real time like MAESTRO.
It validates on MAESTRO validation when that split is packed. A second
variant adds MAESTRO train (`MAESTRO_ROOT` at prep). To get Aria:

```bash
A=/scratch/$USER/aria-midi
J1=$(sbatch --parsable --export=ALL,ARIA_ROOT=$A slurm/aria_download.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --export=ALL,CORPUS=aria_dedup,MIDI_DIRS=$A/deduped,MAESTRO_ROOT= slurm/prep_data.sbatch)
sbatch --dependency=afterok:$J2 --export=ALL,CORPUS=aria_dedup slurm/midi_rvq_train.sbatch
```

From release/, after the time corpus and the MAESTRO pack:

```bash
J1=$(sbatch --parsable --export=ALL,CORPUS=time_piano slurm/midi_rvq_train.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --export=ALL,CKPT=ckpt/midi_rvq_time_piano_q4x1024_d512_batch128/ slurm/midi_rvq_eval.sbatch)
sbatch --dependency=afterok:$J2 --export=ALL,CKPT=ckpt/midi_rvq_time_piano_q4x1024_d512_batch128/ slurm/midi_rvq_export.sbatch
```

- `eval` writes whole-piece F1 on MAESTRO test as JSON next to the
  checkpoint.
- `export` writes `data/maestro_<split>.midi_codes.npy`, where row i is
  the same 20 ms as row i of `.codes.npy`.
- A `CKPT` folder means the best `val_note_f1` in it.

## Things that fail silently if changed

- **Polyphony.** The duet models read tensors tokenized with at most four
  notes per frame (`MAX_POLYPHONY=4`, which also selects
  `data/pop909_*_cp4_v2.pt` through `MELCHORD_CP`). The single-stream models
  use 16. Neither is stored in the checkpoint; a mismatch loads and runs but
  degrades the music. The scripts set both.
- **Chord program.** The duet models were trained with the chord stream on
  program 0, the single-stream models with chords on program 48 in a merged
  file. `stage_prompts.sh` prepares both versions of every prompt.
- **Excluded songs.** Songs 506 and 786 have no chord inside the prompt
  window and 456 has no Whole-Song Gen output; all systems skip them
  (`EXCLUDE_SONGS`).

## Citation

```bibtex
@inproceedings{li2026duet,
  title  = {Duet: Coordinating Pretrained Language Models for Joint Generation of Melody and Harmony},
  author = {Li, Xinyue and Xia, Gus and Wang, Ziyu},
  year   = {2026}
}
```

## Acknowledgements

The pretrained backbone is the symbolic-music foundation model of Jiang et
al., "Versatile Symbolic Music-for-Music Modeling via Function Alignment"
(ISMIR 2025). The data is POP909 (Wang et al., ISMIR 2020). The MoE RoFormer
is a modification of HuggingFace transformers (Apache-2.0; see
`third_party/transformers_roformer_overlay/LICENSE`). The external baselines
are cloned from their authors' repositories at setup time.
