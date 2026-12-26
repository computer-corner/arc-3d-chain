"""Pure-PyTorch stand-in for the flash_attn varlen API (TRELLIS.2 sparse attention on XPU/CPU).
Packs variable-length segments into a padded batch and runs F.scaled_dot_product_attention.
Layouts follow flash_attn: q [Nq,H,D], k/v [Nk,H,D], kv [Nk,2,H,D], qkv [N,3,H,D]; cu_seqlens int32 [B+1]."""
import torch, torch.nn.functional as F

def _pad(x, cu, L):
    B = cu.numel() - 1
    lens = (cu[1:] - cu[:-1]).long()
    idx = torch.arange(L, device=x.device)[None, :]
    mask = idx < lens[:, None]                          # [B,L]
    out = x.new_zeros((B, L) + x.shape[1:])
    out[mask] = x
    return out, mask

def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False, **kw):
    cq, ck = cu_seqlens_q.to(q.device), cu_seqlens_k.to(q.device)
    lq = (cq[1:] - cq[:-1]); lk = (ck[1:] - ck[:-1])
    B = lq.numel(); Lq, Lk = int(max_seqlen_q), int(max_seqlen_k)
    if B == 1 or (bool((lq == Lq).all()) and bool((lk == Lk).all())):   # fast path, no padding
        qb = q.view(B, Lq, *q.shape[1:]).transpose(1, 2)
        kb = k.view(B, Lk, *k.shape[1:]).transpose(1, 2)
        vb = v.view(B, Lk, *v.shape[1:]).transpose(1, 2)
        o = F.scaled_dot_product_attention(qb, kb, vb, scale=softmax_scale, is_causal=causal)
        return o.transpose(1, 2).reshape(q.shape[0], *o.shape[1:2], o.shape[-1])
    qb, mq = _pad(q, cq, Lq); kb, mk = _pad(k, ck, Lk); vb, _ = _pad(v, ck, Lk)
    am = mk[:, None, None, :]                            # [B,1,1,Lk] key padding
    o = F.scaled_dot_product_attention(qb.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2),
                                       attn_mask=am, scale=softmax_scale)
    return o.transpose(1, 2)[mq]

def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kw):
    return flash_attn_varlen_func(q, kv[:, 0], kv[:, 1], cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kw)

def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, **kw):
    return flash_attn_varlen_func(qkv[:, 0], qkv[:, 1], qkv[:, 2], cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, **kw)

def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):  # [B,L,H,D]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale, is_causal=causal)
    return o.transpose(1, 2)
def flash_attn_kvpacked_func(q, kv, **kw): return flash_attn_func(q, kv[:, :, 0], kv[:, :, 1], **kw)
def flash_attn_qkvpacked_func(qkv, **kw): return flash_attn_func(qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2], **kw)
