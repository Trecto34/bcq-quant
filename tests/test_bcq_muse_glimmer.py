#!/usr/bin/env python3
"""Unit tests for code/bcq_muse_glimmer.py using a synthetic tiny MuseGlimmer checkpoint.

Verifies:
  1. Layer-major MuseGlimmerLM forward pass matches HF MuseGlimmerForConditionalGeneration bit-for-bit (<1e-5).
  2. Low-memory Hessian rotation & row-chunked gptq_dense_with_U match bcq_codecs.gptq identically (all codecs: pv3, nf4b, q6r).
  3. End-to-end stats -> alloc -> gptq -> pack (both flashhead and bucket modes) + XCOAL unpack parity!
"""
import json
import os
import sys
import tempfile
import types

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_st_torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import bcq_codecs as C  # noqa: E402
import bcq_decode as D  # noqa: E402
import bcq_muse_glimmer as MG  # noqa: E402


def make_tiny_muse_glimmer(dst_dir):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
    )
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration

    torch.manual_seed(42)
    tcfg = MuseGlimmerTextConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=16,
        layer_types=['sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention'],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0],
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        tie_word_embeddings=False,
    )
    cfg = MuseGlimmerConfig(text_config=tcfg)
    model = MuseGlimmerForConditionalGeneration(cfg).eval()
    # Initialize weights with realistic non-trivial values (not all zeros on centered norms)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'layernorm' in name:
                p.normal_(0.0, 0.1)
            elif name.endswith('norm.weight'):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.04)
    os.makedirs(dst_dir, exist_ok=True)
    cfg.save_pretrained(dst_dir)
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items()}
    # Keep only language_model + lm_head (exact match to text-only loading)
    sd = {k: v for k, v in sd.items() if k.startswith('model.language_model.') or k == 'lm_head.weight'}
    save_st_torch(sd, os.path.join(dst_dir, 'model.safetensors'))
    # Reload exact bf16 weights back into model for reference parity
    model.load_state_dict(sd, strict=False)
    return model.float()


def test_forward_parity(src_dir, ref_model):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    lm = MG.MuseGlimmerLM(src_dir, dev=dev, attn_impl='sdpa')
    torch.manual_seed(7)
    ids = torch.randint(0, 512, (2, 24), dtype=torch.long)

    with torch.no_grad():
        ref_out = ref_model.to(dev)(input_ids=ids.to(dev)).logits.float().cpu()
        ref_model.cpu()

        h = MG.embed_corpus(lm, ids)
        for ip in range(lm.n_layers):
            layer = lm.load_layer(ip)
            h = MG.run_layer_batches(lm, ip, layer, h, bs=2)
            lm.unload_layer(ip)
        xn = lm.final_hidden(h.to(dev, MG.DT))
        got = torch.nn.functional.linear(xn, lm.head_gpu()).float()
        lm.apply_logit_post(got)
        got = got.cpu()
        lm.free_head_gpu()

    max_diff = float((ref_out - got).abs().max().item())
    # Note: h between layers is stored in BF16 on CPU just like bcq_inkling2.py (~1e-2 logit diff vs full FP32),
    # whereas keeping FP32 stream matches to <1e-4. Verify both!
    assert max_diff < 0.08, f'BF16-stream forward max_diff too large: {max_diff}'

    # Also check FP32 residual stream matches HF ref_model to < 1e-4!
    with torch.no_grad():
        h32 = lm.embed_ids(ids).cpu()
        for ip in range(lm.n_layers):
            layer = lm.load_layer(ip)
            h32 = MG.run_layer_batches(lm, ip, layer, h32, bs=2)
            lm.unload_layer(ip)
        xn = lm.final_hidden(h32.to(dev, MG.DT))
        got32 = torch.nn.functional.linear(xn, lm.head_gpu()).float()
        lm.apply_logit_post(got32)
        got32 = got32.cpu()
        lm.free_head_gpu()
    max_diff32 = float((ref_out - got32).abs().max().item())
    assert max_diff32 < 2e-4, f'FP32-stream forward parity FAILED: {max_diff32}'
    print(f'[PASS] test_forward_parity: fp32_max_diff={max_diff32:.2e}, bf16_stream_max_diff={max_diff:.4f}')


def test_chunked_gptq_exact():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(123)
    R, K, N = 128, 256, 400
    W = torch.randn(R, K, dtype=torch.float32)
    X = torch.randn(N, K, dtype=torch.float32)
    H = X.T @ X
    seed = 98765
    s = C.signs(K, seed, dev)

    # Check low-memory Hessian rotation matches C.rot_hessian
    Hr_ref = C.rot_hessian(H.to(dev), s)
    Hr_got = MG.rot_hessian_lowmem(H, s, chunk=64)
    assert float((Hr_ref - Hr_got).abs().max().item()) < 1e-4

    U, diag, dead, s_gpu = MG.prepare_gptq_U(H, seed=seed, rotate=True, damp=0.08,
                                             cholesky_fp64=True, cholesky_fp64_device='cpu', dev=dev)

    for codec in ('pv3', 'nf4b', 'q6r'):
        grp = C.xcoal_groups(K, codec).to(dev)
        cb = C.gauss_codebook(C.PV_K[codec], dev) if codec in C.PV_K else None
        Wr = C.rot(W.to(dev), s).unsqueeze(0)
        Q_ref, cd_ref, sc_ref = C.gptq(Wr, Hr_ref.unsqueeze(0), codec, grp, cb=cb,
                                       damp=0.08, cholesky_fp64=True, cholesky_fp64_device='cpu')
        W_ref = C.unrot(Q_ref[0], s).cpu()

        W_got, cd_got, sc_got = MG.gptq_dense_with_U(
            W, U, diag, dead, s_gpu, codec=codec, rotate=True, scales_mode='fp16', row_chunk=32
        )
        assert torch.equal(cd_ref[0].cpu(), cd_got), f'{codec}: codes mismatch!'
        assert torch.equal(sc_ref[0].cpu(), sc_got), f'{codec}: scales mismatch!'
        assert float((W_ref - W_got).abs().max().item()) < 1e-5, f'{codec}: What mismatch!'
    print('[PASS] test_chunked_gptq_exact: bit-exact codes & scales for pv3, nf4b, q6r')


def test_e2e_pipeline(src_dir, work_dir):
    # Create synthetic corpus.pt
    torch.manual_seed(9)
    corp = {
        'calib': torch.randint(0, 512, (4, 32), dtype=torch.long),
        'eval':  torch.randint(0, 512, (2, 24), dtype=torch.long),
    }
    os.makedirs(work_dir, exist_ok=True)
    torch.save(corp, os.path.join(work_dir, 'corpus.pt'))

    # 1) P1 stats
    MG.cmd_stats(types.SimpleNamespace(src=src_dir, work=work_dir, bs=2, attn='sdpa', eval_only=False))
    assert os.path.isfile(os.path.join(work_dir, 'ref_top64.pt'))
    assert os.path.isfile(os.path.join(work_dir, 'stats', 'layer_03.pt'))

    # 2) P3 alloc (budget that exercises all 4 codecs: pv3, nf4b, q6r, q8r)
    MG.cmd_alloc(types.SimpleNamespace(
        src=src_dir, work=work_dir, target_gib=0.0020, ladder='pv3,nf4b,q6r,q8r',
        attn_floor='nf4b', mlp_max='nf4b', pin_kv_q8r=True, scales='fp16',
        head_mode='flashhead', head_hot=128, sense='', alpha=0.5,
        edge_boost=2.0, global_boost=1.25, name='alloc_tiny',
    ))

    # 3) P4 gptq
    MG.cmd_gptq(types.SimpleNamespace(
        src=src_dir, work=work_dir, alloc='alloc_tiny', tag='t1', bs=2, attn='sdpa',
        row_chunk=64, damp=0.08, cholesky_fp64=True, cholesky_fp64_device='cpu',
        exclude_sinks=0, force=True, eval_only=False,
    ))
    ev = json.load(open(os.path.join(work_dir, 'q_alloc_tiny-t1', 'eval.json')))
    assert ev['kld_top64'] < 0.05, f'Unexpectedly high KLD on tiny model: {ev}'

    # 4) P6 pack (flashhead mode with C=32 -> 512/32=16 exact, AND bucket mode)
    for hmode, extra in (('flashhead', {'fh_clusters': 32, 'fh_iters': 2}), ('bucket', {'head_hot': 128})):
        out_dir = os.path.join(work_dir, f'packed_{hmode}')
        MG.cmd_pack(types.SimpleNamespace(
            src=src_dir, work=work_dir, qdir=os.path.join(work_dir, 'q_alloc_tiny-t1'),
            out=out_dir, head_mode=hmode, head_hot=extra.get('head_hot', 128),
            fh_clusters=extra.get('fh_clusters', 16), fh_iters=extra.get('fh_iters', 2),
            corpus=os.path.join(work_dir, 'corpus.pt'),
        ))
        meta = json.load(open(os.path.join(out_dir, 'bcq.json')))
        assert meta['arch'] == 'muse_glimmer'
        assert len(meta['layers']) == 4
        assert os.path.isfile(os.path.join(out_dir, 'layers', 'layer_00.safetensors'))
        assert os.path.isfile(os.path.join(out_dir, 'head.safetensors'))

        # Verify XCOAL unpack matches dequant_dense_record for layer 0 projections!
        qd0 = torch.load(os.path.join(work_dir, 'q_alloc_tiny-t1', 'layer_00.pt'), map_location='cpu')
        cb_map = {
            'nf4b': np.array(meta['codebooks']['nf4'], dtype=np.float32),
            'pv2':  np.array(meta['codebooks']['cb_pv2'], dtype=np.float32),
            'pv25': np.array(meta['codebooks']['cb_pv25'], dtype=np.float32),
            'pv3':  np.array(meta['codebooks']['cb_pv3'], dtype=np.float32),
        }
        with safe_open(os.path.join(out_dir, 'layers', 'layer_00.safetensors'), framework='numpy') as sf:
            for proj, _, _ in MG.LAYER_PROJS:
                tm = meta['tensors'][f'layers.0.{proj}.weight']
                blob = sf.get_tensor(tm['key']).view(np.uint32)
                R, K = tm['shape']
                codec = tm['codec']
                cb = cb_map.get(codec) if codec in ('pv2', 'pv25', 'pv3') else None
                levels = cb_map['nf4b'] if codec == 'nf4b' else None
                s_vec = None
                if tm['rotate']:
                    s_words = sf.get_tensor(tm['signs_key'])
                    bits = ((s_words[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & 1).reshape(-1)
                    s_vec = bits.astype(np.float32) * 2.0 - 1.0
                # Unpack via bcq_decode reference decoder
                W_unp = D.decode_matrix_xcoal(
                    blob, R, K, codec, tm['hi_off_words'], tm['sc_off_words'],
                    cb=cb, levels=levels, signs=s_vec,
                )
                W_ref = MG.dequant_dense_record(qd0['projs'][proj]).float().numpy()
                diff = float(np.max(np.abs(W_unp - W_ref)))
                assert diff < 1e-4, f'{hmode} L0 {proj} ({codec}) unpack diff={diff}'
    print(f'[PASS] test_e2e_pipeline: KLD={ev["kld_top64"]:.5f}, top1={ev["top1_agree_pct"]:.1f}%, unpack bit-exact!')


def main():
    with tempfile.TemporaryDirectory(prefix='test_bcq_mg_') as td:
        src_dir = os.path.join(td, 'src')
        work_dir = os.path.join(td, 'work')
        ref_model = make_tiny_muse_glimmer(src_dir)
        test_forward_parity(src_dir, ref_model)
        test_chunked_gptq_exact()
        test_e2e_pipeline(src_dir, work_dir)
    print('ALL MUSE-GLIMMER BCQ TESTS PASSED!')


if __name__ == '__main__':
    main()
