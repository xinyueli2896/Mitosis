"""Parallel-diffusion inference for M2CDuetBlockDiffusion (variant A.3).

Per frame t we run K+1 refinement passes through the global stack with
decreasing noise level k = K, K-1, ..., 0. At each round both query
slots are refined simultaneously and their estimates are fed back as
the next round's slot inputs:

  Round r = K  : both slots = mask_emb + k_emb_*(K)         -> (m_K, c_K)
  Round r = K-1: slot_* = encode(prev_est) + k_emb_*(K-1)   -> (m_{K-1}, c_{K-1})
  ...
  Round r = 0  : slot_* = encode(prev_est) + k_emb_*(0)     -> (m_0, c_0)

Only the round-0 outputs are committed. After K rounds both modalities
have iteratively conditioned on each other's previous-round estimate at
the same target frame -- the parallel-Gibbs approximation of "equalize
by adding" within frame t.

Mode support: same 5 modes as A.2 (co, mel2chord, chord2mel, mel_only,
chord_only). When one modality is `('given', frame)` or `'silence'`,
that slot is held constant across all rounds at the encoded action
frame with k_emb_*(0), and we only refine the slot of the sampled
modality. When both modalities are given/silence, no model call is
needed for that step.

Single-song CLI:

    python cp_transformer_m2c_duet_block_diffusion_inference.py \\
        --mode co \\
        --ckpt ckpt/<run>/last.ckpt \\
        --melody input/some_drums.mid \\
        --chord  input/some_nondrum.mid \\
        --output-dir temp/diffusion_inference \\
        --prompt-length 64 --gen-length 384 \\
        --temperature 1.0 --max-polyphony 16 --model-size large \\
        --refine-steps 4
"""

import os as _os
import sys as _sys
_MOE_ROOT = _os.path.join(_os.path.dirname(__file__),
                           "transformers_roformer_moe", "src")
if _MOE_ROOT not in _sys.path:
    _sys.path.insert(0, _MOE_ROOT)

import torch

from cp_transformer_m2c_duet_block_diffusion import M2CDuetBlockDiffusion, JF_ORDERS
from cp_transformer_m2c_moe import TRAIN_LENGTH
from cp_transformer_m2c_jointattn_inference import (  # noqa: F401
    decode_m2c_frames,
    _infer_global_num_layers,
    resolve_best_ckpt,
    run_one,
    run_folder,
)
from cp_transformer_m2c_moe_inference import resolve_frame


def load_model(ckpt_path, model_size='large', with_velocity=False,
               moe_num_experts=4, moe_topk=2, moe_intermediate_size=None,
               global_num_layers=None, preserve_program=True,
               min_acc_tokens_before_eos=0, gate_init_bias=-10.0,
               diffusion_K=None):
    ckpt_path = resolve_best_ckpt(ckpt_path)
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if global_num_layers is None:
        global_num_layers, source = _infer_global_num_layers(
            ckpt_path, ck, model_size,
        )
        print(f'[load_model] global_num_layers={global_num_layers} '
              f'(auto-detected from {source})')

    # Try to recover K from the ckpt's k_emb shape if not given.
    state_dict_keys = (
        ck['state_dict'].keys() if isinstance(ck, dict) and 'state_dict' in ck
        else ck.keys() if isinstance(ck, dict) else []
    )
    # Scheme detection: v1.1 ckpts carry the slot_rope_aligned_flag
    # buffer (value 1 for the aligned scheme, 0 for a --legacy_slot_rope
    # ablation run); v1.0 ckpts lack the key entirely. Legacy-scheme
    # ckpts trained the slots at constant end-of-sequence phase, so
    # inference must zero-pad the clean stream (the decode loop reads
    # model.slot_rope_aligned).
    _sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    _flag_key = next(
        (k for k in state_dict_keys if k.endswith('slot_rope_aligned_flag')),
        None,
    )
    slot_rope_aligned = bool(_sd[_flag_key].item()) if _flag_key else False
    # v1.2 ckpts additionally carry time_rope_aligned_flag (rotary index
    # = physical // 2, m_t/c_t share position t). Absent in v1.0/v1.1.
    _tflag_key = next(
        (k for k in state_dict_keys if k.endswith('time_rope_aligned_flag')),
        None,
    )
    time_rope_aligned = bool(_sd[_tflag_key].item()) if _tflag_key else False
    scheme = ('v1.2 time-aligned scheme' if time_rope_aligned
              else 'v1.1 aligned scheme' if slot_rope_aligned
              else 'legacy v1.0 -> decode-time padding')
    print(f'[load_model] slot_rope_aligned={slot_rope_aligned} '
          f'time_rope_aligned={time_rope_aligned} ({scheme})')
    # A.2.moe_improved detection: the per-modality router bias is a real
    # parameter (ffn.modality_bias), so its presence in the state dict IS
    # the flag. Building the model without it would silently drop the
    # learned bias (strict=False) and decode with a router trained to
    # rely on it.
    moe_modality_bias = any(k.endswith('ffn.modality_bias')
                            for k in state_dict_keys)
    print(f'[load_model] moe_modality_bias={moe_modality_bias}'
          f'{" (A.2.moe_improved)" if moe_modality_bias else ""}')
    # A.2.moe_permod detection: per-modality router matrices. Same
    # principle -- the gate_m/gate_c keys' presence IS the flag; building
    # without them would leave the model with a fresh shared gate while
    # silently dropping both trained routers.
    moe_modality_gates = any(k.endswith('ffn.gate_m.weight')
                             for k in state_dict_keys)
    print(f'[load_model] moe_modality_gates={moe_modality_gates}'
          f'{" (A.2.moe_permod)" if moe_modality_gates else ""}')
    # A.2.moe_hardroute detection: hard routing adds no weights, so the
    # variant is carried by a registered buffer instead. Building without
    # it would decode a disjoint-pool model as if every expert were
    # reachable from either stream -- silently wrong, no error.
    moe_modality_hard_route = any(k.endswith('ffn.hard_route_flag')
                                  for k in state_dict_keys)
    print(f'[load_model] moe_modality_hard_route={moe_modality_hard_route}'
          f'{" (A.2.moe_hardroute)" if moe_modality_hard_route else ""}')
    # A.4 detection: the buffer travels in the ckpt with its VALUE (0/1),
    # unlike the presence-is-the-flag parameters, so read it.
    token_level_mask = False
    for k in state_dict_keys:
        if k.endswith('token_level_mask_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            token_level_mask = bool(int(sd_tmp[k].item()))
            break
    print(f'[load_model] token_level_mask={token_level_mask}'
          f'{" (A.4)" if token_level_mask else ""}')
    # A.8 detection: the block size travels in the ckpt as a buffer
    # VALUE. It must be restored, or the model would build A.3 masks and
    # the decode would take the single-frame path -- a silent
    # train/decode mismatch, which is exactly what A.8 exists to avoid.
    query_block = 1
    for k in state_dict_keys:
        if k.endswith('query_block_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            query_block = max(int(sd_tmp[k].item()), 1)
            break
    print(f'[load_model] query_block={query_block}'
          f'{" (A.8: BLOCK decode)" if query_block > 1 else ""}')
    # A.9 / A.3f detection: buffer VALUE, must be restored -- decoding
    # with the other mask gives the slot one frame more or less context
    # than it trained with, silently.
    slot_sees_prev_frame = False
    for k in state_dict_keys:
        if k.endswith('slot_sees_prev_frame_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            slot_sees_prev_frame = bool(int(sd_tmp[k].item()))
            break
    print(f'[load_model] slot_sees_prev_frame={slot_sees_prev_frame}'
          f'{" (A.9/A.3f: slot reads frame t-1)" if slot_sees_prev_frame else ""}')
    # residual_refine: the projections are real parameters, so their
    # presence IS the flag. Building without them would read the slot
    # hidden raw, which the run never trained to stand alone.
    residual_refine = any(k.endswith('res_proj_m.weight') for k in state_dict_keys)
    # hold_tokens: buffer VALUE (H); the decode must build frames with the
    # same held-note prefix the run trained on.
    hold_tokens = 0
    for k in state_dict_keys:
        if k.endswith('hold_tokens_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            hold_tokens = int(sd_tmp[k].item())
            break
    print(f'[load_model] hold_tokens={hold_tokens}')
    # joint_frame: buffer VALUE (order code); the head reads both rows of
    # a frame and samples the merged frame, so the decode must know.
    joint_frame = ''
    for k in state_dict_keys:
        if k.endswith('joint_frame_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            code = int(sd_tmp[k].item())
            joint_frame = {v: n for n, v in JF_ORDERS.items()}.get(code, '')
            break
    print(f'[load_model] joint_frame={joint_frame or "off"}')
    # global_joint_attn: buffer VALUE; the global layers read the same
    # weights through one joint softmax instead of the gated passes.
    global_joint_attn = 0
    for k in state_dict_keys:
        if k.endswith('global_joint_attn_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            global_joint_attn = int(sd_tmp[k].item())
            break
    print(f'[load_model] global_joint_attn={global_joint_attn}')
    # Two-backbone Duet (duet_experts): per-stream local modules and
    # LayerNorms are real parameters, so their keys are the flags. Built
    # without them, strict=False would drop the chord stream's copies and
    # decode both streams with the melody expert's local model.
    dual_local = any(k.startswith('local_encoder_c.') for k in state_dict_keys)
    stream_ln = any('.ln_attn.ln_c.' in k for k in state_dict_keys)
    print(f'[load_model] dual_local={dual_local} stream_ln={stream_ln}')
    # no_query: trained without draft / query slots -> AR rows only
    no_query = False
    for k in state_dict_keys:
        if k.endswith('no_query_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            no_query = bool(int(sd_tmp[k].item()))
            break
    print(f'[load_model] no_query={no_query}')
    print(f'[load_model] residual_refine={residual_refine}'
          f'{" (slot = AR row + correction)" if residual_refine else ""}')
    # A.3c: conditional-slot training share, informational (decode is
    # chosen by A3_SCHEDULE; ctc_* is the matching schedule).
    for k in state_dict_keys:
        if k.endswith('cond_slot_prob_flag'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            csp = float(sd_tmp[k].item())
            if csp > 0:
                print(f'[load_model] cond_slot_prob={csp:.2f} (A.3c: trained in the '
                      f'commit-then-condition regime; decode with A3_SCHEDULE=ctc_*)')
            break
    # Cross-pair low-rank projections: the delta weights are real
    # parameters, so their presence IS the flag and the A matrix's first
    # dimension is the rank. Building without them would drop the trained
    # cross pathways (strict=False) and decode through the shared ones.
    cross_lora_rank = 0
    for k in state_dict_keys:
        if k.endswith('.lq_m.A'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            cross_lora_rank = int(sd_tmp[k].shape[0])
            break
    print(f'[load_model] cross_lora_rank={cross_lora_rank}'
          f'{" (cross-pair low-rank Q/K/V)" if cross_lora_rank else ""}')
    # Low-rank experts over one shared FFN: the per-expert delta weights
    # are real parameters, so their presence IS the flag and the A
    # matrix's first dimension is the rank. Building the full-copy pool
    # instead would leave every expert at random init (strict=False).
    moe_expert_lora_rank = 0
    for k in state_dict_keys:
        if k.endswith('.ffn.lfc1.0.A'):
            sd_tmp = ck['state_dict'] if 'state_dict' in ck else ck
            moe_expert_lora_rank = int(sd_tmp[k].shape[0])
            break
    print(f'[load_model] moe_expert_lora_rank={moe_expert_lora_rank}'
          f'{" (low-rank experts over one shared FFN)" if moe_expert_lora_rank else ""}')
    # Expert pool size: the full-copy pool's fc1.<j> keys ARE the count
    # (a pool with shared backbone experts has more than the default 4).
    _ids = [int(k.split('.ffn.fc1.')[1].split('.')[0]) for k in state_dict_keys
            if k.startswith('global_layers.0.ffn.fc1.') and k.endswith('.weight')]
    if _ids and max(_ids) + 1 != moe_num_experts:
        print(f'[load_model] moe_num_experts={max(_ids) + 1} (from the ckpt; '
              f'{moe_num_experts} was passed)')
        moe_num_experts = max(_ids) + 1
    if diffusion_K is None:
        for key, name in (('k_emb_m.weight', 'k_emb_m'),
                          ('k_emb_c.weight', 'k_emb_c')):
            if key in state_dict_keys:
                sd = ck['state_dict'] if 'state_dict' in ck else ck
                diffusion_K = sd[key].shape[0] - 1
                print(f'[load_model] diffusion_K={diffusion_K} (inferred from {name})')
                break
        if diffusion_K is None:
            diffusion_K = 4
            print(f'[load_model] diffusion_K={diffusion_K} (default; ckpt has '
                  f'no k_emb_* weights -- probably an A.2 ckpt being loaded '
                  f'into A.3 for compatibility testing)')

    net = M2CDuetBlockDiffusion(
        large=(model_size == 'large'),
        with_velocity=with_velocity,
        moe_num_experts=moe_num_experts,
        moe_topk=moe_topk,
        moe_intermediate_size=moe_intermediate_size,
        global_num_layers=global_num_layers,
        preserve_program=preserve_program,
        min_acc_tokens_before_eos=min_acc_tokens_before_eos,
        gate_init_bias=gate_init_bias,
        diffusion_K=diffusion_K,
        slot_rope_aligned=slot_rope_aligned,
        time_rope_aligned=time_rope_aligned,
        slot_sees_prev_frame=slot_sees_prev_frame,
        residual_refine=residual_refine,
        hold_tokens=hold_tokens,
        joint_frame=joint_frame,
        global_joint_attn=global_joint_attn,
        dual_local=dual_local,
        stream_ln=stream_ln,
        no_query=no_query,
        moe_modality_bias=moe_modality_bias,
        moe_modality_gates=moe_modality_gates,
        moe_modality_hard_route=moe_modality_hard_route,
        token_level_mask=token_level_mask,
        query_block=query_block,
        cross_lora_rank=cross_lora_rank,
        moe_expert_lora_rank=moe_expert_lora_rank,
    )
    state = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    missing, unexpected = net.load_state_dict(state, strict=False)
    # EMA weights (--ema_decay runs): decoded by default, as validation
    # (and so best-ckpt selection) ran on them; A3_EMA=0 decodes the
    # live weights instead.
    ema = ck.get('ema_state_dict') if isinstance(ck, dict) else None
    if ema and _os.environ.get('A3_EMA', '1') != '0':
        params = dict(net.named_parameters())
        n_ema = 0
        with torch.no_grad():
            for k, v in ema.items():
                if k in params and params[k].shape == v.shape:
                    params[k].copy_(v.to(params[k].dtype))
                    n_ema += 1
        print(f'[load_model] EMA weights loaded ({n_ema}/{len(ema)} tensors, '
              f'decay {ck.get("ema_decay")}); A3_EMA=0 for the live weights')
    elif ema:
        print('[load_model] A3_EMA=0: live weights (the checkpoint also has EMA ones)')
    if missing:
        print(f'[load_model] missing keys ({len(missing)}): {missing[:5]}'
              f'{"..." if len(missing) > 5 else ""}')
    if unexpected:
        print(f'[load_model] unexpected keys ({len(unexpected)}): {unexpected[:5]}'
              f'{"..." if len(unexpected) > 5 else ""}')
    # A3_DISABLE_LORA=cross|expert|all (2026-09-23): decode a low-rank
    # checkpoint with its deltas switched OFF, an exact ablation of what
    # the adapters contribute. Zeroing B makes every delta identically
    # zero: 'cross' returns the cross pathways to the per-stream
    # projections, 'expert' returns every expert to the shared base FFN
    # (the frozen pretrained one on a frozen-base run), 'all' does both.
    _disable = _os.environ.get('A3_DISABLE_LORA', '').strip().lower()
    if _disable:
        assert _disable in ('cross', 'expert', 'all'), _disable
        n_cross = n_exp = 0
        with torch.no_grad():
            for name, mod in net.named_modules():
                if not hasattr(mod, 'B') or not hasattr(mod, 'A'):
                    continue
                is_expert = '.lfc1.' in name or '.lfc2.' in name
                if _disable in ('cross', 'all') and not is_expert:
                    mod.B.zero_(); n_cross += 1
                if _disable in ('expert', 'all') and is_expert:
                    mod.B.zero_(); n_exp += 1
        print(f'[load_model] A3_DISABLE_LORA={_disable}: zeroed '
              f'{n_cross} cross-pair and {n_exp} expert deltas')
    # Free-running routing statistics (env-activated, like the A3_*
    # decode knobs, so every driver that loads through here gets it
    # without CLI plumbing): accumulate every MoE routing decision this
    # process makes and report + dump JSON at exit.
    _stats_out = _os.environ.get('MOE_ROUTING_STATS')
    if _stats_out:
        from moe_runtime_stats import attach as _attach_routing_stats
        _attach_routing_stats(net, _stats_out)
    return net


def _token_confidences(model, h_pred, tokens, type_id):
    """Teacher-forced per-token probabilities of a sampled frame.

    Mirrors the training query-logits path: embed [SOS, tokens][:-1]
    with the type embedding, local_decode conditioned on h_pred, gather
    each sampled token's probability. Returns [B, S] confidences (pad
    positions get +inf so they are never selected for re-masking).
    """
    B, S = tokens.shape
    device = tokens.device
    sos = torch.full((B, 1), model.tokenizer.sos_token, dtype=torch.long,
                     device=device)
    x = torch.cat([sos, tokens], dim=1)                      # [B, S+1]
    two = getattr(model, 'dual_local', False) and int(type_id) == 1
    word = (model.local_embedding_c if two else model.local_embedding)(x)
    type_emb = model.token_type_embeddings(
        torch.full((B, S + 1), type_id, dtype=torch.long, device=device))
    emb = (word + type_emb)[:, :-1]                          # [B, S, H]
    logits = model.local_decode(h_pred, emb, modality=int(type_id))  # [B, S, V]
    probs = torch.softmax(logits.float(), dim=-1)
    conf = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    conf = torch.where(tokens == model.tokenizer.pad_token,
                       torch.full_like(conf, float('inf')), conf)
    return conf


def _remask_lowest(model, tokens, conf, frac):
    """A.4 decode schedule: re-mask the lowest-confidence non-pad tokens.

    frac in [0, 1] is the target masked fraction (k/K for the level the
    slot is about to enter). Per item, n = round(frac * n_maskable)
    lowest-confidence tokens are replaced by the frame mask id. frac=0
    returns tokens unchanged.
    """
    if frac <= 0:
        return tokens
    B, S = tokens.shape
    maskable = tokens != model.tokenizer.pad_token
    n_maskable = maskable.sum(dim=1)                          # [B]
    n_mask = (frac * n_maskable.float()).round().long()       # [B]
    order = conf.argsort(dim=1)               # ascending; pads (+inf) last
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(S, device=tokens.device)
                   .unsqueeze(0).expand(B, S))
    drop = ranks < n_mask.unsqueeze(1)
    return torch.where(
        drop, torch.full_like(tokens, model.frame_mask_token), tokens)


def _build_slot(model, mode, prev_est_h, action_frame_h, r, K, slot_idx, B):
    """Construct a query slot input at refinement round r.

    Args:
        mode: 'sample' (refine across rounds) or 'committed' (held constant).
        prev_est_h: [B, 1, H] previous-round estimate's frame embedding, or
            None at round r==K when there is no previous estimate.
        action_frame_h: [B, 1, H] encoded given/silence frame, used when
            mode == 'committed'.
        r: current refinement round in [0, K].
        K: total noise bins.
        slot_idx: 0 for mod-a (mel/drum), 1 for mod-b (chord/nondrum).
        B: batch size. Must be passed explicitly -- at round K for a
            sampling modality BOTH prev_est_h and action_frame_h are None
            (mask emb only), so it cannot be inferred from the tensors.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    if mode == 'sample':
        if r == K:
            base = (model.mask_m_emb if slot_idx == 0 else model.mask_c_emb)
            base = base.view(1, 1, -1).expand(B, 1, -1).to(dtype=dtype)
        else:
            base = prev_est_h.to(dtype=dtype)
        # k-embedding at the current noise level.
        k_emb = (model.k_emb_m if slot_idx == 0 else model.k_emb_c)
        k_e = k_emb(torch.tensor(r, device=device, dtype=torch.long))
        k_e = k_e.view(1, 1, -1).expand(B, 1, -1).to(dtype=dtype)
    else:
        # Committed: held at k=0 across all rounds.
        base = action_frame_h.to(dtype=dtype)
        k_emb = (model.k_emb_m if slot_idx == 0 else model.k_emb_c)
        k_e = k_emb(torch.tensor(0, device=device, dtype=torch.long))
        k_e = k_e.view(1, 1, -1).expand(B, 1, -1).to(dtype=dtype)

    return base + k_e


def general_inference_block(model, gen_length, B, subseq_len, temperature,
                            mel_action_fn, chord_action_fn,
                            K_refine=None, seed_from_ar=True,
                            final_temperature=None):
    """A.8 BLOCK decode: draft, refine and commit Bk frames at a time.

    The single-frame loop refines one frame against a fully committed
    past. A.8 trains slots as a CONTIGUOUS BLOCK -- every slot sees the
    prefix before the block and every other slot in it -- so its decode
    must present the same picture: Bk frame-pairs un-committed at once,
    mutually visible, refined together, committed together. That is the
    whole point of the variant (train/decode structural identity), and
    it also costs K+1 forwards per Bk frames instead of per frame.

    Differences from the single-frame loop, all forced by the block:
      * AR seeding applies to the FIRST frame of the block only -- the
        clean heads predict one frame ahead, and frames t0+1.. have no
        committed predecessor to be seeded from. They start masked.
      * the adaptive silent-frame early exit is skipped: silence is a
        per-frame property and the block commits jointly.
      * token re-masking (A.4) is not applied; A.8 builds on the
        frame-level kernels (A.3 / A.7).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    tokenizer = model.tokenizer
    H = model.hidden_size
    K = K_refine if K_refine is not None else model.diffusion_K
    Bk = max(int(getattr(model, 'query_block_flag', 1)), 1)
    if final_temperature is None:
        final_temperature = temperature
    draft_temperature = None
    env_dt = _os.environ.get('A3_DRAFT_TEMP')
    if env_dt is not None:
        draft_temperature = float(env_dt)
    print(f'[gen] BLOCK decode: Bk={Bk} frames per cycle, K={K}')

    h_buffer = torch.zeros(B, 0, H, device=device, dtype=dtype)
    mel_frames, chord_frames = [], []

    t = 0
    while t < gen_length:
        blk = min(Bk, gen_length - t)
        frames = list(range(t, t + blk))
        if t % 10 < blk:
            print(f'[gen] frames {frames[0]}..{frames[-1]}/{gen_length}')

        m_actions = [mel_action_fn(f) for f in frames]
        c_actions = [chord_action_fn(f) for f in frames]
        m_samp = [a == 'sample' for a in m_actions]
        c_samp = [a == 'sample' for a in c_actions]

        # Given frames are resolved once and held at k_emb(0) all rounds.
        m_tok = [None] * blk
        c_tok = [None] * blk
        m_act_h = [None] * blk
        c_act_h = [None] * blk
        for j in range(blk):
            if not m_samp[j]:
                m_tok[j] = resolve_frame(m_actions[j], B, subseq_len,
                                          tokenizer, device)
                m_act_h[j] = model._encode_frame(m_tok[j], 0).to(dtype=dtype)
            if not c_samp[j]:
                c_tok[j] = resolve_frame(c_actions[j], B, subseq_len,
                                          tokenizer, device)
                c_act_h[j] = model._encode_frame(c_tok[j], 1).to(dtype=dtype)

        if any(m_samp) or any(c_samp):
            sos = model._assemble_sos(B, device, dtype)
            h_clean = torch.cat([sos, h_buffer], dim=1)
            clean_len = h_clean.shape[1]
            # Frame indices must be >= 1 and distinct (forward asserts
            # both); the very first block is shifted up by one, matching
            # the single-frame loop's T_query = max(t, 1) convention.
            base = max(frames[0], 1)
            tq = tuple(range(base, base + blk))

            prev_m = [None] * blk
            prev_c = [None] * blk
            last_m = [None] * blk
            last_c = [None] * blk

            for r in range(K, -1, -1):
                slots = []
                for j in range(blk):
                    slots.append(_build_slot(
                        model, 'sample' if m_samp[j] else 'committed',
                        prev_m[j], m_act_h[j], r, K, 0, B))
                    slots.append(_build_slot(
                        model, 'sample' if c_samp[j] else 'committed',
                        prev_c[j], c_act_h[j], r, K, 1, B))
                h_in = torch.cat([h_clean] + slots, dim=1)
                h_global, _ = model._run_global_stack(h_in, T_query=tq)

                temp_r = (final_temperature if r == 0
                          else (draft_temperature
                                if draft_temperature is not None
                                else temperature))
                temp_r = max(temp_r, 1e-4)

                for j in range(blk):
                    if r == K and seed_from_ar and j == 0:
                        # only the block's first frame has a committed
                        # predecessor to be AR-seeded from
                        h_m_pred = h_global[:, clean_len - 2]
                        h_c_pred = h_global[:, clean_len - 1]
                    else:
                        h_m_pred = h_global[:, clean_len + 2 * j]
                        h_c_pred = h_global[:, clean_len + 2 * j + 1]
                    if m_samp[j]:
                        last_m[j] = model.local_sampling(
                            h_m_pred, max_subseq_len=subseq_len,
                            temperature=temp_r, token_type_id=0)
                        prev_m[j] = model._encode_frame(
                            last_m[j], 0).to(dtype=dtype)
                    if c_samp[j]:
                        last_c[j] = model.local_sampling(
                            h_c_pred, max_subseq_len=subseq_len,
                            temperature=temp_r, token_type_id=1)
                        prev_c[j] = model._encode_frame(
                            last_c[j], 1).to(dtype=dtype)

            for j in range(blk):
                if m_samp[j]:
                    m_tok[j] = last_m[j]
                if c_samp[j]:
                    c_tok[j] = last_c[j]

        for j in range(blk):
            if m_tok[j] is None:
                m_tok[j] = resolve_frame(m_actions[j], B, subseq_len,
                                          tokenizer, device)
            if c_tok[j] is None:
                c_tok[j] = resolve_frame(c_actions[j], B, subseq_len,
                                          tokenizer, device)
            mel_frames.append(m_tok[j])
            chord_frames.append(c_tok[j])
            h_buffer = torch.cat(
                [h_buffer,
                 model._encode_frame(m_tok[j], 0).to(dtype=dtype),
                 model._encode_frame(c_tok[j], 1).to(dtype=dtype)], dim=1)
        t += blk

    return mel_frames, chord_frames


def general_inference_diffusion(model, gen_length, B, subseq_len, temperature,
                                  mel_action_fn, chord_action_fn,
                                  K_refine=None, seed_from_ar=True,
                                  final_temperature=None):
    """Parallel-diffusion AR decoding loop.

    Dispatches to general_inference_block for A.8 checkpoints (block
    size > 1), so every existing driver picks up the matching decode
    without new plumbing.

    For each step t in 0..gen_length-1, determines per-modality actions
    via mel_action_fn(t) / chord_action_fn(t). For sampling actions,
    runs K+1 refinement rounds at the query slots and commits the final
    estimate. For 'given' / 'silence', uses the action's frame directly
    and holds the corresponding slot constant across rounds.

    seed_from_ar (default True): in the FIRST round (r = K, query slots
    masked), read the initial drafts from the AR clean-stream positions
    (h_global[clean_len-2] / [clean_len-1], the shifted next-frame heads)
    instead of the query-slot outputs. Rationale: the query slots' mask
    only reaches committed content up to frame t-2 and, at round K, the
    partner slot is empty -- making the blind slot outputs the
    worst-informed predictions in the whole process. The AR heads see one
    more frame of committed history (through frame t-1 of both streams,
    incl. the frame pass), so they produce a strictly better-informed
    blind draft at zero extra cost (same forward). Total forward count is
    unchanged (K+1); only which positions are decoded in round one
    differs. Rounds r < K read the query slots as usual.

    K_refine: number of refinement rounds. None -> model.diffusion_K.
    K_refine=0 with seed_from_ar means: ONE forward, commit the AR-head
    drafts directly, never decode the slots -- i.e. A.1-style decoding
    on the A.3 checkpoint. This is the bisect knob for diagnosing
    slot-pathway collapse: if K_refine=0 sounds fine but K_refine=K goes
    silent after the prompt, the refinement rounds (under-trained slot
    denoisers / exposure gap on self-generated slot content) are what
    destroys the output, not the backbone.

    final_temperature: sampling temperature at the LAST (committed)
    round, with linear annealing from `temperature` at round K. Default
    None -> same as `temperature` (no annealing, backwards compatible).
    Recommended ~0.7 when refinement outputs sound chaotic: early rounds
    keep exploration, the committed round takes the denoiser's
    high-confidence mode instead of a fresh temperature-1 sample.

    Env overrides (read per call, so sbatch --export works):
      A3_REFINE_STEPS   int, same as K_refine.
      A3_SEED_FROM_AR   '0' disables the AR seed.
      A3_FINAL_TEMP     float, same as final_temperature.
      A3_SCHEDULE       'refine' (default) or ctc_m / ctc_c / ctc_alt /
                        ctc2_*: commit-then-condition (see the code), or
                        joint: leaderless draft-and-denoise -- one
                        forward drafts BOTH streams from the AR heads,
                        both drafts go into their slots as committed
                        content (k=0), one more forward reads both
                        refined frames out of the slots.
      A3_CTC_DENOISE_LEADER  '1' (default): in the ctc denoise forward
                        BOTH slots are read out -- the follower from its
                        empty slot given the leader's draft, and the
                        leader from its own slot, x* -> x. '0' keeps the
                        draft as the leader's committed value (the
                        pre-2026-09-23 behaviour).

    Returns (mel_frames, chord_frames), each a list of [B, subseq_len].
    """
    tokenizer = model.tokenizer
    if int(getattr(model, 'query_block_flag', 1)) > 1:
        return general_inference_block(
            model, gen_length, B, subseq_len, temperature,
            mel_action_fn, chord_action_fn,
            K_refine=K_refine, seed_from_ar=seed_from_ar,
            final_temperature=final_temperature)

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    H = model.hidden_size

    env_k = _os.environ.get('A3_REFINE_STEPS')
    if K_refine is None and env_k is not None:
        K_refine = int(env_k)
        print(f'[gen] A3_REFINE_STEPS={K_refine} (env override)')
    if _os.environ.get('A3_SEED_FROM_AR') == '0':
        seed_from_ar = False
        print('[gen] A3_SEED_FROM_AR=0 (env override)')
    env_ft = _os.environ.get('A3_FINAL_TEMP')
    if final_temperature is None and env_ft is not None:
        final_temperature = float(env_ft)
        print(f'[gen] A3_FINAL_TEMP={final_temperature} (env override)')
    env_tp = _os.environ.get('A3_TOP_P')
    if env_tp is not None:
        model.sampling_top_p = float(env_tp)
        print(f'[gen] A3_TOP_P={model.sampling_top_p} (nucleus sampling)')
    # A3_DRAFT_TEMP: temperature for all NON-final rounds (r > 0),
    # overriding the linear anneal. Lets you invert the schedule --
    # sharp, stable drafts (e.g. 0.7) with a diverse final commit
    # (final_temperature 0.9-1.0) -- which fights repetition: the
    # committed token stream keeps entropy while the scaffold the
    # rounds condition on stays clean.
    if final_temperature is None:
        final_temperature = temperature
    env_dt = _os.environ.get('A3_DRAFT_TEMP')
    draft_temperature = float(env_dt) if env_dt is not None else None
    if draft_temperature is not None:
        print(f'[gen] A3_DRAFT_TEMP={draft_temperature} (piecewise schedule: '
              f'drafts@{draft_temperature}, commit@{final_temperature})')
    # A3_ADAPTIVE=1: skip refinement rounds on frames where either
    # stream's seed-round frame is SILENT. Refinement's value is mutual
    # negotiation between two active voices; with one voice silent there
    # is nothing to negotiate and extra rounds only inject drift
    # (listening tests: K=4 > K=0 when drums are present, K=4 <= K=0 on
    # no-drum prompts). Silence = frame whose first token is EOS.
    adaptive = _os.environ.get('A3_ADAPTIVE') == '1'
    if adaptive:
        print('[gen] A3_ADAPTIVE=1 (skip refinement on silent-frame steps)')
    # A3_SCHEDULE: 'refine' (default, K+1 parallel rounds) or
    # commit-then-condition, the MaskGIT-style schedule the model file
    # lists as option (b): seed both drafts from the AR heads, COMMIT
    # one stream's draft into its slot (k=0), predict the other from a
    # fully masked slot (k=K) in one more forward, so the follower is
    # an exact one-direction conditional on the leader's current frame
    # -- the 'one committed, one masked' regime A.3 trains on.
    #   ctc_m   melody leads, chord conditioned      (harmonisation)
    #   ctc_c   chord leads, melody conditioned
    #   ctc_alt leader alternates with frame parity
    #   ctc2_*  a second pass re-predicts the leader conditioned on
    #           the committed follower (two conditionals, 3 forwards)
    # Diagnostic for the E1 coupling deficit: refinement drafts the two
    # slots from partner-masked inputs and the slots were shown to read
    # little partner content; ctc removes the marginal step entirely.
    schedule = _os.environ.get('A3_SCHEDULE', 'refine')
    ctc_passes, ctc_leader = 0, None
    # Draft-and-denoise (2026-09-23): the denoise forward reads out BOTH
    # appended slots. The leader's slot holds its draft x* as committed
    # content (k=0, the regime the query loss trains on) and emits x; the
    # follower's slot is empty (k=K) and emits y given x*. Both replace
    # the draft in the committed history. A3_CTC_DENOISE_LEADER=0 reads
    # out the follower only and commits the draft as the leader.
    ctc_denoise_leader = _os.environ.get('A3_CTC_DENOISE_LEADER', '1') == '1'
    # Follower draft mix (2026-09-23): the follower's own AR draft y* is
    # sampled in the draft forward and then discarded. With
    # A3_CTC_FOLLOWER_MIX=w in (0, 1] the follower is instead sampled
    # from a per-sub-token mixture of its denoised distribution (given
    # x*) and its draft distribution (the AR head's), weight w on the
    # draft; A3_CTC_MIX_MODE=linear (mixture, default) or geo (weighted
    # logits, a product of experts). w=0 is the plain path.
    ctc_follower_mix = float(_os.environ.get('A3_CTC_FOLLOWER_MIX', '0'))
    ctc_mix_mode = _os.environ.get('A3_CTC_MIX_MODE', 'linear')
    assert 0.0 <= ctc_follower_mix <= 1.0, ctc_follower_mix
    assert ctc_mix_mode in ('linear', 'geo'), ctc_mix_mode
    # joint (leaderless draft-and-denoise, the duet_stale decode): the
    # regime the stale-draft model trains on, where BOTH query slots hold
    # a stale AR draft and each slot emits its stream's clean frame.
    joint = schedule == 'joint'
    # A3_JOINT_MIX=w (2026-10-20): in the joint refine forward, sample
    # each stream from a per-sub-token mixture of its slot's refined
    # distribution and its own AR head's (the head that drafted it),
    # weight w on the AR head; A3_CTC_MIX_MODE picks linear or geo as
    # for the ctc follower mix. Symmetric: both streams are mixed alike.
    joint_mix = float(_os.environ.get('A3_JOINT_MIX', '0'))
    assert 0.0 <= joint_mix <= 1.0, joint_mix
    joint_rounds = int(_os.environ.get('A3_JOINT_ROUNDS', '1'))
    assert joint_rounds >= 1, joint_rounds
    if getattr(model, 'no_query', False):
        # no query slots were trained: the AR rows' joint draw is final
        joint_rounds = 0
        print('[gen] no_query checkpoint: AR rows only, no slot refine')
    jf = bool(getattr(model, 'joint_frame', ''))
    if jf and not joint:
        raise ValueError('joint_frame checkpoints decode with A3_SCHEDULE=joint')
    if jf and getattr(model, 'hold_tokens', 0):
        raise ValueError('joint_frame is not wired for hold_tokens')
    # A3_PARTNER_CFG=w (2026-10-21, partner guidance): every global-stack
    # forward of the joint decode runs twice, as is and with all the
    # cross-stream gates at 0 (each stream alone); each sub-token is then
    # drawn from uncond + w * (cond - uncond). w=1 is the plain decode.
    # Meaningful for a checkpoint trained with --partner_drop_prob.
    partner_cfg = float(_os.environ.get('A3_PARTNER_CFG', '1'))
    if partner_cfg != 1.0:
        if not joint:
            raise ValueError('A3_PARTNER_CFG is wired for A3_SCHEDULE=joint only')
        if joint_mix > 0:
            raise ValueError('A3_PARTNER_CFG and A3_JOINT_MIX both use the '
                             'second context; pick one')
        trained_p = float(getattr(model, 'partner_drop_prob_flag', torch.zeros(())).item())
        print(f'[gen] A3_PARTNER_CFG={partner_cfg}: partner guidance '
              f'(checkpoint partner_drop_prob={trained_p})')
        if trained_p <= 0:
            print('[gen] WARNING: this checkpoint never trained without the '
                  'partner stream; its unconditional branch is off-distribution')
    guided = partner_cfg != 1.0
    # A3_SOLO=1 (jm_separable checkpoints): every stream alone -- every
    # global-stack forward with the cross-stream gates at 0 and every
    # local pass block-masked, so each stream is generated exactly as
    # its own single-stream model would (export_single_stream.py).
    solo = _os.environ.get('A3_SOLO', '0') == '1'
    model.jm_solo = solo
    solo_keep = None
    if solo:
        if not bool(getattr(model, 'jm_separable_flag', torch.zeros(())).item()):
            raise ValueError('A3_SOLO needs a checkpoint trained with --jm_separable')
        if guided or joint_mix > 0 or not joint:
            raise ValueError('A3_SOLO decodes with A3_SCHEDULE=joint, no guidance, no AR mix')
        print('[gen] A3_SOLO: each stream generated alone (no partner at either level)')
    # A3_MASK_STEPS=n: rounds of the masked joint frame's decode
    # (joint_frame='masked'); 4 by default, 1 fills every slot at once.
    # A3_MASK_ORDER=conf|random|ancestral: unmask most confident first
    # (MaskGIT), in a random order on the cosine count schedule, or by
    # the reverse process of --jm_diffusion's linear schedule (each
    # masked slot revealed with prob 1/(steps - r)); unset or empty is
    # ancestral for a --jm_diffusion checkpoint and conf otherwise.
    # A3_MASK_REFINE=R, A3_MASK_REFINE_MODE=stream|conf|edit: R more
    # rounds once the frame is full -- re-mask one whole stream and fill
    # it again given the other (alternating, random first), re-mask the
    # least-liked quarter of slots, or edit visible notes in place.
    # A3_MASK_EDIT=0|1: edit visible notes during the unmasking rounds;
    # A3_MASK_EDIT_MARGIN=nats the new note must win by. Edits read the
    # visible-slot outputs only a --jm_edit_prob checkpoint trained, so
    # they default on for one and are refused for any other.
    if getattr(model, 'joint_frame', '') == 'masked':
        model.jm_steps = int(_os.environ.get('A3_MASK_STEPS', '4'))
        diffusion = bool(getattr(model, 'jm_diffusion_flag', torch.zeros(())).item())
        model.jm_order = (_os.environ.get('A3_MASK_ORDER', '')
                          or ('ancestral' if diffusion else 'conf'))
        model.jm_refine = int(_os.environ.get('A3_MASK_REFINE', '0'))
        model.jm_refine_mode = _os.environ.get('A3_MASK_REFINE_MODE', 'stream')
        trained_edit = float(getattr(model, 'jm_edit_prob_flag', torch.zeros(())).item())
        # unset or empty: on exactly for a --jm_edit_prob checkpoint
        model.jm_edit = (_os.environ.get('A3_MASK_EDIT', '')
                         or ('1' if trained_edit > 0 else '0')) == '1'
        model.jm_edit_margin = float(_os.environ.get('A3_MASK_EDIT_MARGIN', '1.0'))
        assert model.jm_order in ('conf', 'random', 'ancestral'), model.jm_order
        assert model.jm_refine_mode in ('stream', 'conf', 'edit'), model.jm_refine_mode
        if trained_edit <= 0 and (model.jm_edit or (
                model.jm_refine > 0 and model.jm_refine_mode == 'edit')):
            raise ValueError('A3_MASK_EDIT / A3_MASK_REFINE_MODE=edit need a '
                             'checkpoint trained with --jm_edit_prob')
        if model.jm_solo and model.jm_refine > 0 and model.jm_refine_mode != 'stream':
            raise ValueError('A3_SOLO refines with A3_MASK_REFINE_MODE=stream only '
                             '(the other modes rank both streams\' slots together)')
        print(f'[gen] masked joint frame: {model.jm_steps} unmasking round(s), '
              f'order {model.jm_order}, {model.jm_refine} refine round(s)'
              f'{f" ({model.jm_refine_mode})" if model.jm_refine else ""}, '
              f'edits {"on" if model.jm_edit else "off"}'
              f'{f" (margin {model.jm_edit_margin})" if model.jm_edit else ""}'
              f' [checkpoint jm_edit_prob={trained_edit}]')
    if joint:
        print(f'[gen] A3_SCHEDULE=joint: leaderless draft-and-denoise '
              f'(both drafts committed, one refine forward), '
              f'AR mix {joint_mix} ({ctc_mix_mode}), {joint_rounds} round(s)')
    elif schedule.startswith('ctc'):
        base, _, lead = schedule.partition('_')
        ctc_passes = 2 if base == 'ctc2' else 1
        ctc_leader = lead or 'm'
        assert ctc_leader in ('m', 'c', 'alt'), schedule
        print(f'[gen] A3_SCHEDULE={schedule}: draft-and-denoise, '
              f'leader={ctc_leader}, passes={ctc_passes}, '
              f'denoise_leader={int(ctc_denoise_leader)}, '
              f'follower_mix={ctc_follower_mix} ({ctc_mix_mode})')
    # A.4 decode schedule: feed the next round a PARTIALLY re-masked
    # draft -- the (r-1)/K lowest-confidence tokens replaced by the
    # frame mask id -- matching the graded corruption the token-level
    # variant trained on. Default ON for A.4 ckpts; A3_TOKEN_REMASK=0
    # falls back to full-draft re-embedding (the plain schedule, which
    # A.4 also trained on via its k=0-adjacent draws).
    token_remask = (getattr(model, 'token_level_mask', False)
                    and _os.environ.get('A3_TOKEN_REMASK') != '0')
    if getattr(model, 'token_level_mask', False):
        print(f'[gen] A.4 ckpt: token-level re-masking '
              f'{"ON" if token_remask else "OFF (A3_TOKEN_REMASK=0)"}')

    def _is_silent(tokens):
        return tokens is not None and bool(
            (tokens[:, 0] == tokenizer.eos_token).all())

    K = K_refine if K_refine is not None else model.diffusion_K
    assert K >= 0
    assert K >= 1 or seed_from_ar, (
        'K_refine=0 requires seed_from_ar (there is no slot estimate to '
        'commit otherwise)'
    )

    h_buffer = torch.zeros(B, 0, H, device=device, dtype=dtype)
    mel_frames = []
    chord_frames = []

    # A3_LOCK_PROGRAM=1: each stream samples only the MIDI program its
    # given (prompt) frames carry most often, per batch item, so a
    # program-tagged model keeps melody and chords on their own programs
    # (e.g. chords on 48) instead of drifting to the other stream's or a
    # stray one. Without it every program 0..127 stays a legal token.
    # Streams whose prompt is silent stay unconstrained.
    lock_program = (_os.environ.get('A3_LOCK_PROGRAM', '0') == '1'
                    and getattr(model, 'preserve_program', False))
    prog_counts = torch.zeros(2, B, 128, device=device)
    model._program_lock = None

    def _count_programs(frame, i):
        progs = frame[:, 0::2]
        ok = progs < 128
        prog_counts[i].scatter_add_(1, progs.clamp(max=127) * ok,
                                    ok.to(prog_counts.dtype))

    # hold_tokens checkpoints: every frame carries its held notes in
    # front (see HOLD_BASE in the model module). They follow from the
    # committed history -- sound_end[i, b, p] is the frame where stream
    # i's latest note of pitch p stops -- so the decode builds them: given
    # frames are packed with them, sampled frames get them as a forced
    # prefix (model._hold_prefix, read by local_sampling). Frames grow
    # from subseq_len to subseq_len + 2*H tokens; the midi writer skips
    # held notes (duration index past the templates).
    hold = int(getattr(model, 'hold_tokens', 0))
    S_on = subseq_len
    model._hold_prefix = None
    if hold:
        from cp_transformer_m2c_duet_block_diffusion import (
            pack_held_frames, onset_notes, held_pair_mask)
        subseq_len = S_on + 2 * hold
        sound_end = torch.full((2, B, 128), -1, dtype=torch.long, device=device)
        print(f'[gen] hold_tokens={hold}: frames carry their held notes '
              f'({S_on} -> {subseq_len} tokens)')

    def _with_held(frame, i, t):
        if not hold or frame.shape[1] != S_on:
            return frame
        return pack_held_frames(sound_end[i] > t, prog_counts[i].argmax(-1),
                                frame, hold, tokenizer)

    def _held_prefix(i, t):
        empty = torch.full((B, S_on), tokenizer.pad_token, dtype=torch.long,
                           device=device)
        f = _with_held(empty, i, t)
        return torch.where(held_pair_mask(f), f, torch.full_like(f, tokenizer.pad_token))

    def _commit_onsets(frame, i, t):
        is_note, _, pitch, dfr = onset_notes(frame, tokenizer.pad_token)
        end = torch.where(is_note, t + dfr, torch.full_like(dfr, -1))
        sound_end[i].scatter_reduce_(1, pitch, end, reduce='amax')

    for t in range(gen_length):
        if t % 10 == 0:
            print(f'[gen] step {t}/{gen_length}  (K_refine={K})')

        m_action = mel_action_fn(t)
        c_action = chord_action_fn(t)
        m_sampling = (m_action == 'sample')
        c_sampling = (c_action == 'sample')
        need_model = m_sampling or c_sampling

        m_tokens = None
        c_tokens = None
        # action-frame encodings for non-sampling modalities (held constant
        # across all refinement rounds).
        m_action_h = None
        c_action_h = None
        if not m_sampling:
            m_frame = resolve_frame(m_action, B, subseq_len, tokenizer, device)
            if lock_program or hold:
                _count_programs(m_frame, 0)
            m_frame = _with_held(m_frame, 0, t)
            m_tokens = m_frame
            m_action_h = model._encode_frame(m_frame, 0).to(dtype=dtype)  # [B, 1, H]
        if not c_sampling:
            c_frame = resolve_frame(c_action, B, subseq_len, tokenizer, device)
            if lock_program or hold:
                _count_programs(c_frame, 1)
            c_frame = _with_held(c_frame, 1, t)
            c_tokens = c_frame
            c_action_h = model._encode_frame(c_frame, 1).to(dtype=dtype)
        if lock_program:
            seen = prog_counts.sum(-1) > 0                       # [2, B]
            lock = torch.where(seen, prog_counts.argmax(-1),
                               torch.full(seen.shape, -1, dtype=torch.long,
                                          device=device))
            model._program_lock = {0: lock[0], 1: lock[1]}
        if hold:
            model._hold_prefix = {0: _held_prefix(0, t), 1: _held_prefix(1, t)}

        if need_model:
            # Build the clean prefix once per step.
            sos = model._assemble_sos(B, device, dtype)
            h_clean = torch.cat([sos, h_buffer], dim=1)   # [B, 2+2t, H]
            clean_committed_len = h_clean.shape[1]
            T_query = max(t, 1)   # parent's convention; T_query>=1 keeps masks non-empty

            # --- RoPE-phase alignment with training -------------------
            # At training the clean stream is ALWAYS full length
            # (2*TRAIN_LENGTH positions), so the two query slots always
            # sit at rotary phase 2*TRAIN_LENGTH{, +1} regardless of
            # T_query. Appending the slots directly after 2+2t committed
            # positions puts them at a phase the slot pathway has NEVER
            # been trained at (relative distances to visible keys are
            # disjoint from training's for small t), which degrades slot
            # predictions into sparse/EOS-biased garbage. Fix: zero-pad
            # the clean stream out to the training length before
            # appending the slots. The pad rows are inert: slot rows
            # cannot attend them (pred-frame >= T_query is masked),
            # committed rows cannot (causal), and we never read pad
            # outputs. Env A3_PAD_FRAMES overrides the pad target
            # (frames per modality); '0' disables padding entirely.
            env_pad = _os.environ.get('A3_PAD_FRAMES')
            if env_pad is not None:
                pad_frames_target = int(env_pad)
            elif (getattr(model, 'slot_rope_aligned', False)
                  or getattr(model, 'time_rope_aligned', False)):
                # v1.1/v1.2 aligned schemes: the slots are rotary-indexed
                # from T_query inside _run_global_stack (v1.1: physical
                # 2*T_query+2/+3; v1.2: both at T_query+1), so their
                # phase already matches training at any t. No padding.
                pad_frames_target = 0
            else:
                pad_frames_target = TRAIN_LENGTH
            target_clean_len = max(2 * pad_frames_target,
                                    clean_committed_len)
            if target_clean_len > clean_committed_len:
                pad = torch.zeros(B, target_clean_len - clean_committed_len,
                                   H, device=device, dtype=dtype)
                h_clean_padded = torch.cat([h_clean, pad], dim=1)
            else:
                h_clean_padded = h_clean

            # Track previous-round estimates as encoded embeddings.
            prev_m_h = None
            prev_c_h = None
            last_m_tokens = None
            last_c_tokens = None

            if ctc_passes or joint:
                # --- commit-then-condition / joint ---------------------
                # seed: both slots masked (r=K), drafts from the AR heads
                slot_m = _build_slot(model, 'sample' if m_sampling else 'committed',
                                     None, m_action_h, K, K, 0, B)
                slot_c = _build_slot(model, 'sample' if c_sampling else 'committed',
                                     None, c_action_h, K, K, 1, B)
                h_in = torch.cat([h_clean_padded, slot_m, slot_c], dim=1)
                if solo and solo_keep is None:
                    solo_keep = torch.zeros(B, device=device)
                h_global, _ = model._run_global_stack(h_in, T_query=T_query,
                                                      partner_keep=solo_keep)
                clean_len = h_clean.shape[1]
                # the AR heads' contexts, kept for the follower draft mix
                h_ar = {0: h_global[:, clean_len - 2], 1: h_global[:, clean_len - 1]}
                h_ar_u = None
                if guided:
                    # the same forward with each stream alone
                    alone = torch.zeros(B, device=device)
                    h_global_u, _ = model._run_global_stack(
                        h_in, T_query=T_query, partner_keep=alone)
                    h_ar_u = {0: h_global_u[:, clean_len - 2],
                              1: h_global_u[:, clean_len - 1]}
                cur = {0: m_tokens, 1: c_tokens}
                if jf and m_sampling != c_sampling:
                    raise NotImplementedError(
                        'joint_frame decodes co-generation only (both '
                        'streams sampled, or both given)')
                if jf:
                    # one joint draw for both streams' frame t
                    cur[0], cur[1], _, _ = model.joint_sampling(
                        h_ar[0], h_ar[1], subseq_len, temperature=temperature,
                        h_m_u=h_ar_u[0] if guided else None,
                        h_c_u=h_ar_u[1] if guided else None, cfg_w=partner_cfg)
                if m_sampling and not jf:
                    cur[0] = model.local_sampling(h_global[:, clean_len - 2],
                                                  max_subseq_len=subseq_len,
                                                  temperature=temperature,
                                                  token_type_id=0,
                                                  h_alt=h_ar_u[0] if guided else None,
                                                  alt_weight=partner_cfg, mix_mode='cfg')
                if c_sampling and not jf:
                    cur[1] = model.local_sampling(h_global[:, clean_len - 1],
                                                  max_subseq_len=subseq_len,
                                                  temperature=temperature,
                                                  token_type_id=1,
                                                  h_alt=h_ar_u[1] if guided else None,
                                                  alt_weight=partner_cfg, mix_mode='cfg')
                sampling = {0: m_sampling, 1: c_sampling}
                if joint:
                    # both drafts committed (k=0), no leader; a given
                    # stream keeps its action frame, as in the seed.
                    # A3_JOINT_ROUNDS=n repeats the refine, each round
                    # reading the previous round's refined frames.
                    for _r in range(joint_rounds):
                        slots = [_build_slot(model, 'committed', None,
                                             model._encode_frame(cur[i], i).to(dtype=dtype),
                                             0, K, i, B) for i in (0, 1)]
                        h_in = torch.cat([h_clean_padded, slots[0], slots[1]], dim=1)
                        h_global, _ = model._run_global_stack(h_in, T_query=T_query,
                                                              partner_keep=solo_keep)
                        h_slot = {i: model.residual_slot_out(
                            h_global[:, -2 if i == 0 else -1], h_ar[i], i) for i in (0, 1)}
                        h_slot_u = None
                        if guided:
                            # cut off from each other, a slot no longer
                            # reads the partner's draft either
                            h_global_u, _ = model._run_global_stack(
                                h_in, T_query=T_query, partner_keep=alone)
                            h_slot_u = {i: model.residual_slot_out(
                                h_global_u[:, -2 if i == 0 else -1], h_ar_u[i], i)
                                for i in (0, 1)}
                        if jf:
                            cur[0], cur[1], _, _ = model.joint_sampling(
                                h_slot[0], h_slot[1],
                                subseq_len, temperature=final_temperature,
                                h_m_u=h_slot_u[0] if guided else None,
                                h_c_u=h_slot_u[1] if guided else None,
                                cfg_w=partner_cfg)
                            continue
                        for i in (0, 1):
                            if sampling[i]:
                                # slot positions: melody at -2, chord at -1
                                if guided:
                                    alt, alt_w, mode = h_slot_u[i], partner_cfg, 'cfg'
                                else:
                                    alt = h_ar[i] if joint_mix > 0 else None
                                    alt_w, mode = joint_mix, ctc_mix_mode
                                cur[i] = model.local_sampling(
                                    h_slot[i],
                                    max_subseq_len=subseq_len,
                                    temperature=final_temperature, token_type_id=i,
                                    h_alt=alt, alt_weight=alt_w, mix_mode=mode)
                    order = []
                else:
                    lead = {'m': 0, 'c': 1, 'alt': t % 2}[ctc_leader]
                    order = [(lead, 1 - lead)]
                    if ctc_passes == 2:
                        order.append((1 - lead, lead))
                for ld, fo in order:
                    if not sampling[fo]:
                        continue        # follower is given: nothing to predict
                    lead_h = model._encode_frame(cur[ld], ld).to(dtype=dtype)
                    slots = [None, None]
                    slots[ld] = _build_slot(model, 'committed', None, lead_h,
                                            0, K, ld, B)
                    slots[fo] = _build_slot(model, 'sample', None, None,
                                            K, K, fo, B)
                    h_in = torch.cat([h_clean_padded, slots[0], slots[1]], dim=1)
                    h_global, _ = model._run_global_stack(h_in, T_query=T_query)
                    # slot positions: melody at -2, chord at -1
                    h_pred = model.residual_slot_out(
                        h_global[:, -2 if fo == 0 else -1], h_ar[fo], fo)
                    new_fo = model.local_sampling(
                        h_pred, max_subseq_len=subseq_len,
                        temperature=final_temperature, token_type_id=fo,
                        h_alt=h_ar[fo] if ctc_follower_mix > 0 else None,
                        alt_weight=ctc_follower_mix, mix_mode=ctc_mix_mode)
                    if ctc_denoise_leader and sampling[ld]:
                        # the leader's slot denoises its draft in the same forward
                        h_lead = model.residual_slot_out(
                            h_global[:, -2 if ld == 0 else -1], h_ar[ld], ld)
                        cur[ld] = model.local_sampling(h_lead, max_subseq_len=subseq_len,
                                                       temperature=final_temperature,
                                                       token_type_id=ld)
                    cur[fo] = new_fo
                last_m_tokens, last_c_tokens = cur[0], cur[1]
                K_loop = -1        # skip the refinement loop below
            else:
                K_loop = K

            for r in range(K_loop, -1, -1):
                slot_m = _build_slot(
                    model,
                    mode=('sample' if m_sampling else 'committed'),
                    prev_est_h=prev_m_h,
                    action_frame_h=m_action_h,
                    r=r, K=K, slot_idx=0, B=B,
                )
                slot_c = _build_slot(
                    model,
                    mode=('sample' if c_sampling else 'committed'),
                    prev_est_h=prev_c_h,
                    action_frame_h=c_action_h,
                    r=r, K=K, slot_idx=1, B=B,
                )

                h_in = torch.cat([h_clean_padded, slot_m, slot_c], dim=1)
                h_global, _ = model._run_global_stack(h_in, T_query=T_query)
                if r == K and seed_from_ar:
                    # Round-one seed: decode the AR clean-stream heads.
                    # Under the shift, clean position 2t predicts m_t and
                    # 2t+1 predicts c_t -- i.e. the last two clean
                    # positions. Better-informed than the blind masked
                    # slots (see docstring).
                    clean_len = h_clean.shape[1]
                    h_m_pred = h_global[:, clean_len - 2]
                    h_c_pred = h_global[:, clean_len - 1]
                else:
                    clean_len = h_clean.shape[1]
                    h_m_pred = model.residual_slot_out(
                        h_global[:, -2], h_global[:, clean_len - 2], 0)
                    h_c_pred = model.residual_slot_out(
                        h_global[:, -1], h_global[:, clean_len - 1], 1)

                # Temperature annealing across rounds: exploration early,
                # near-greedy at the committed round. Linear interpolation
                # from `temperature` at r=K down to final_temperature at
                # r=0. With final_temperature == temperature (default,
                # backwards compatible) this is a no-op.
                if draft_temperature is not None:
                    # Piecewise: every draft round at draft_temperature,
                    # only the committed round at final_temperature.
                    temp_r = final_temperature if r == 0 else draft_temperature
                else:
                    if K > 0:
                        frac = r / K
                    else:
                        frac = 1.0
                    temp_r = final_temperature + (temperature - final_temperature) * frac
                temp_r = max(temp_r, 1e-4)

                if m_sampling:
                    m_tokens_r = model.local_sampling(
                        h_m_pred, max_subseq_len=subseq_len,
                        temperature=temp_r, token_type_id=0,
                    )
                    last_m_tokens = m_tokens_r
                    feed_m = m_tokens_r
                    if token_remask and r > 0 and K > 0:
                        conf = _token_confidences(model, h_m_pred,
                                                   m_tokens_r, 0)
                        feed_m = _remask_lowest(model, m_tokens_r, conf,
                                                 (r - 1) / K)
                    prev_m_h = model._encode_frame(feed_m, 0).to(dtype=dtype)
                if c_sampling:
                    c_tokens_r = model.local_sampling(
                        h_c_pred, max_subseq_len=subseq_len,
                        temperature=temp_r, token_type_id=1,
                    )
                    last_c_tokens = c_tokens_r
                    feed_c = c_tokens_r
                    if token_remask and r > 0 and K > 0:
                        conf = _token_confidences(model, h_c_pred,
                                                   c_tokens_r, 1)
                        feed_c = _remask_lowest(model, c_tokens_r, conf,
                                                 (r - 1) / K)
                    prev_c_h = model._encode_frame(feed_c, 1).to(dtype=dtype)

                # Adaptive early-exit: after the seed round, if either
                # stream's current frame (sampled draft or given action)
                # is silent, commit the seed and skip the refinement.
                if adaptive and r == K:
                    m_probe = last_m_tokens if m_sampling else m_tokens
                    c_probe = last_c_tokens if c_sampling else c_tokens
                    if _is_silent(m_probe) or _is_silent(c_probe):
                        break

            if m_sampling:
                m_tokens = last_m_tokens
            if c_sampling:
                c_tokens = last_c_tokens

        if m_tokens is None:
            m_tokens = _with_held(resolve_frame(m_action, B, subseq_len, tokenizer, device), 0, t)
        if c_tokens is None:
            c_tokens = _with_held(resolve_frame(c_action, B, subseq_len, tokenizer, device), 1, t)
        if hold:
            _commit_onsets(m_tokens, 0, t)
            _commit_onsets(c_tokens, 1, t)

        mel_frames.append(m_tokens)
        chord_frames.append(c_tokens)

        # Commit: encode and append to h_buffer.
        m_h = model._encode_frame(m_tokens, 0).to(dtype=dtype)
        c_h = model._encode_frame(c_tokens, 1).to(dtype=dtype)
        h_buffer = torch.cat([h_buffer, m_h, c_h], dim=1)

    if lock_program and model._program_lock is not None:
        print('[gen] A3_LOCK_PROGRAM: melody program(s) '
              f'{sorted(set(model._program_lock[0].tolist()))}, chord program(s) '
              f'{sorted(set(model._program_lock[1].tolist()))} (-1 = unlocked)')
    model._program_lock = None
    model._hold_prefix = None
    st = getattr(model, 'jm_stats', None)
    if jf and st and st['frames']:
        # running totals over the call (seed and refine draws alike)
        print(f'[gen] masked frame: {st["frames"]} frame draws, '
              f'{st["edits"] / st["frames"]:.3f} edits and '
              f'{st["refined"] / st["frames"]:.3f} refine changes per draw')
    return mel_frames, chord_frames


if __name__ == '__main__':
    # Patch jointattn_inference to use the diffusion loader + refinement
    # decode loop, then defer to its main() which handles the 5-mode CLI.
    import cp_transformer_m2c_jointattn_inference as _ja_inf
    _ja_inf.load_model = load_model
    _ja_inf.general_inference = general_inference_diffusion
    _ja_inf.main()
