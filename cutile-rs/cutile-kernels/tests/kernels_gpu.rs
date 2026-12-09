/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use cutile::cuda_core::Stream;
use cutile::half::f16;
use cutile::prelude::*;
use cutile_kernels::tileir::attention_scheduled::attention_decode_kernel_grouped;
use cutile_kernels::tileir::fused_transformer::{
    qk_norm_rope_kv_decode_raw_f16, qk_norm_rope_kv_prefill_raw_f16,
};
use cutile_kernels::tileir::kvbm::{
    contiguous_to_stacked_f16_generics, copy_contiguous_to_stacked_f16,
    copy_stacked_to_contiguous_f16, stacked_to_contiguous_f16_generics, ContiguousLayout,
    StackedLayout,
};
use cutile_kernels::tileir::moe::group_gemm_f16_nt_desc;
use cutile_kernels::tileir::norms_decode::add_rms_norm_decode_raw_f16;
use cutile_kernels::{
    add_2d_f16, add_rms_norm_f16, add_vec_f16, argmax_blocks_f16, argmax_reduce_blocks_to_u32,
    embedding_batch_f16, embedding_f16, flash_attn_causal_f16, flash_attn_causal_seq_dynpos_f16,
    flash_attn_causal_seq_f16, flash_attn_f16, fmha_causal, fmha_decode_gqa_split,
    fmha_prefill_causal, fmha_prefill_gqa, gather_row_f16, kv_cache_update_f16,
    kv_cache_update_seq_dynpos_f16, kv_cache_update_seq_f16, lm_head_argmax_blocks_f16,
    qk_norm_f16, qk_rope_dynpos_f16, rms_norm_f16, rope_f16, rope_seq_dynpos_f16, rope_seq_f16,
    silu_mul_2d_f16, silu_mul_vec_f16, splitk_reduce_merge,
};

fn on_test_thread(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(32_000_000)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

fn upload<T: DType>(values: &[T], shape: &[usize], stream: &Arc<Stream>) -> Tensor<T> {
    api::copy_host_vec_to_device(&Arc::new(values.to_vec()))
        .reshape(shape)
        .sync_on(stream)
        .unwrap()
}

fn upload_1d<T: DType>(values: &[T], stream: &Arc<Stream>) -> Tensor<T> {
    api::copy_host_vec_to_device(&Arc::new(values.to_vec()))
        .sync_on(stream)
        .unwrap()
}

fn f16_values(len: usize, offset: usize) -> Vec<f16> {
    (0..len)
        .map(|i| f16::from_f32(((i * 17 + offset) % 41) as f32 / 41.0 - 0.5))
        .collect()
}

fn assert_close_f16(actual: &[f16], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (a, &e)) in actual.iter().zip(expected).enumerate() {
        let a = a.to_f32();
        assert!(
            a.is_finite() && (a - e).abs() <= atol + rtol * e.abs(),
            "{label} index={idx}: {a} != {e}"
        );
    }
}

fn assert_close_f32(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= atol + rtol * e.abs(),
            "{label} index={idx}: {a} != {e}"
        );
    }
}

fn cpu_rms_norm_row(x: &[f16], w: &[f16], eps: f32) -> Vec<f32> {
    let n = x.len();
    let rms = (x.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / n as f32 + eps).sqrt();
    x.iter()
        .zip(w)
        .map(|(xv, wv)| xv.to_f32() / rms * wv.to_f32())
        .collect()
}

fn cpu_rope_row(x: &[impl Copy + Into<f32>], inv_freq: &[f32], pos: usize) -> Vec<f32> {
    let half_d = inv_freq.len();
    let mut out = vec![0.0f32; half_d * 2];
    for i in 0..half_d {
        let theta = pos as f32 * inv_freq[i];
        let (s, c) = theta.sin_cos();
        let lo: f32 = x[i].into();
        let hi: f32 = x[half_d + i].into();
        out[i] = lo * c - hi * s;
        out[half_d + i] = hi * c + lo * s;
    }
    out
}

fn cpu_attention_seq(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    q_len: usize,
    q_heads: usize,
    kv_len: usize,
    k_cap: usize,
    d: usize,
    group_size: usize,
    scale: f32,
    causal: bool,
    query_start: usize,
) -> Vec<f32> {
    let mut reference = vec![0.0f32; q_len * q_heads * d];
    for row in 0..q_len {
        for head in 0..q_heads {
            let kv_head = head / group_size;
            let visible = if causal {
                (query_start + row + 1).min(kv_len)
            } else {
                kv_len
            };
            let scores: Vec<f32> = (0..visible)
                .map(|key| {
                    (0..d)
                        .map(|dim| {
                            q[(row * q_heads + head) * d + dim].to_f32()
                                * k[(kv_head * k_cap + key) * d + dim].to_f32()
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for dim in 0..d {
                reference[(row * q_heads + head) * d + dim] = weights
                    .iter()
                    .enumerate()
                    .map(|(key, w)| w * v[(kv_head * k_cap + key) * d + dim].to_f32())
                    .sum::<f32>()
                    / sum;
            }
        }
    }
    reference
}

fn cpu_attention_head_major(
    q: &[f16],
    k: &[f16],
    v: &[f16],
    q_len: usize,
    q_heads: usize,
    kv_len: usize,
    d: usize,
    group_size: usize,
    scale: f32,
    causal: bool,
    query_start: usize,
) -> Vec<f32> {
    let mut reference = vec![0.0f32; q_heads * q_len * d];
    for head in 0..q_heads {
        let kv_head = head / group_size;
        for row in 0..q_len {
            let visible = if causal {
                (query_start + row + 1).min(kv_len)
            } else {
                kv_len
            };
            let scores: Vec<f32> = (0..visible)
                .map(|key| {
                    (0..d)
                        .map(|dim| {
                            q[(head * q_len + row) * d + dim].to_f32()
                                * k[(kv_head * kv_len + key) * d + dim].to_f32()
                        })
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for dim in 0..d {
                reference[(head * q_len + row) * d + dim] = weights
                    .iter()
                    .enumerate()
                    .map(|(key, w)| w * v[(kv_head * kv_len + key) * d + dim].to_f32())
                    .sum::<f32>()
                    / sum;
            }
        }
    }
    reference
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn pointwise_kernels_match_cpu() {
    on_test_thread(|| {
        const ROWS: usize = 4;
        const COLS: usize = 64;
        const BLOCK: usize = 32;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let lhs_h = f16_values(ROWS * COLS, 1);
        let rhs_h = f16_values(ROWS * COLS, 11);
        let lhs = upload(&lhs_h, &[ROWS, COLS], &stream);
        let rhs = upload(&rhs_h, &[ROWS, COLS], &stream);

        let mut out = api::full(f16::NAN, &[ROWS, COLS]).sync_on(&stream).unwrap();
        add_2d_f16((&mut out).partition([1, BLOCK]), &lhs, &rhs)
            .generics(vec![BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        let expected_add: Vec<f32> = lhs_h
            .iter()
            .zip(&rhs_h)
            .map(|(a, b)| a.to_f32() + b.to_f32())
            .collect();
        let actual = out.to_host_vec().sync_on(&stream).unwrap();
        assert_close_f16(&actual, &expected_add, 0.002, 0.002, "add_2d_f16");

        let mut out = api::full(f16::NAN, &[ROWS, COLS]).sync_on(&stream).unwrap();
        silu_mul_2d_f16((&mut out).partition([1, BLOCK]), &lhs, &rhs)
            .generics(vec![BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        let expected_silu: Vec<f32> = lhs_h
            .iter()
            .zip(&rhs_h)
            .map(|(g, u)| {
                let gf = g.to_f32();
                (gf / (1.0 + (-gf).exp())) * u.to_f32()
            })
            .collect();
        let actual = out.to_host_vec().sync_on(&stream).unwrap();
        assert_close_f16(&actual, &expected_silu, 0.002, 0.002, "silu_mul_2d_f16");

        let row_idx = 2usize;
        let mut row_out = api::full(f16::NAN, &[COLS]).sync_on(&stream).unwrap();
        gather_row_f16(
            &lhs,
            (&mut row_out).partition([BLOCK]),
            value(row_idx as i32),
        )
        .generics(vec![BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();
        let actual = row_out.to_host_vec().sync_on(&stream).unwrap();
        assert_eq!(actual, lhs_h[row_idx * COLS..(row_idx + 1) * COLS]);

        let v_lhs_h = f16_values(COLS, 5);
        let v_rhs_h = f16_values(COLS, 19);
        let v_lhs = upload_1d(&v_lhs_h, &stream);
        let v_rhs = upload_1d(&v_rhs_h, &stream);

        let mut out = api::full(f16::NAN, &[COLS]).sync_on(&stream).unwrap();
        add_vec_f16((&mut out).partition([BLOCK]), &v_lhs, &v_rhs)
            .generics(vec![BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        let expected_vadd: Vec<f32> = v_lhs_h
            .iter()
            .zip(&v_rhs_h)
            .map(|(a, b)| a.to_f32() + b.to_f32())
            .collect();
        let actual = out.to_host_vec().sync_on(&stream).unwrap();
        assert_close_f16(&actual, &expected_vadd, 0.002, 0.002, "add_vec_f16");

        let mut out = api::full(f16::NAN, &[COLS]).sync_on(&stream).unwrap();
        silu_mul_vec_f16((&mut out).partition([BLOCK]), &v_lhs, &v_rhs)
            .generics(vec![BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        let expected_vsilu: Vec<f32> = v_lhs_h
            .iter()
            .zip(&v_rhs_h)
            .map(|(g, u)| {
                let gf = g.to_f32();
                (gf / (1.0 + (-gf).exp())) * u.to_f32()
            })
            .collect();
        let actual = out.to_host_vec().sync_on(&stream).unwrap();
        assert_close_f16(&actual, &expected_vsilu, 0.002, 0.002, "silu_mul_vec_f16");
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn embedding_kernels_match_cpu() {
    on_test_thread(|| {
        const VOCAB: usize = 8;
        const TOKENS: usize = 4;
        const D: usize = 64;
        const BLOCK: usize = 32;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let ids_h = [5u32, 0, 7, 2];
        let table_h = f16_values(VOCAB * D, 3);
        let token_ids = upload_1d(&ids_h, &stream);
        let table = upload(&table_h, &[VOCAB, D], &stream);

        let mut expected = Vec::with_capacity(TOKENS * D);
        for &id in &ids_h {
            let id = id as usize;
            expected.extend_from_slice(&table_h[id * D..(id + 1) * D]);
        }

        let mut out_batch = api::full(f16::NAN, &[TOKENS, D]).sync_on(&stream).unwrap();
        embedding_batch_f16(&token_ids, &table, (&mut out_batch).partition([1, BLOCK]))
            .generics(vec![D.to_string(), BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        assert_eq!(out_batch.to_host_vec().sync_on(&stream).unwrap(), expected);

        let mut out_single = api::full(f16::NAN, &[TOKENS, D]).sync_on(&stream).unwrap();
        embedding_f16(&token_ids, &table, (&mut out_single).partition([1, D]))
            .generics(vec![D.to_string(), BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        assert_eq!(out_single.to_host_vec().sync_on(&stream).unwrap(), expected);
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn norm_kernels_match_cpu() {
    on_test_thread(|| {
        const ROWS: usize = 5;
        const N: usize = 64;
        const BLOCK: usize = 32;
        const EPS: f32 = 1e-5;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let x_h = f16_values(ROWS * N, 2);
        let r_h = f16_values(ROWS * N, 13);
        let w_h: Vec<f16> = (0..N)
            .map(|i| f16::from_f32(0.5 + (i % 9) as f32 / 16.0))
            .collect();
        let x = upload(&x_h, &[ROWS, N], &stream);
        let residual = upload(&r_h, &[ROWS, N], &stream);
        let w = upload_1d(&w_h, &stream);

        let mut out = api::full(f16::NAN, &[ROWS, N]).sync_on(&stream).unwrap();
        // SAFETY: x/w/out shapes match N and BLOCK, buffers are contiguous and disjoint.
        unsafe { rms_norm_f16(&x, &w, (&mut out).partition([1, N]), value(EPS)) }
            .generics(vec![N.to_string(), BLOCK.to_string()])
            .sync_on(&stream)
            .unwrap();
        let mut expected_rms = Vec::with_capacity(ROWS * N);
        for row in 0..ROWS {
            expected_rms.extend(cpu_rms_norm_row(&x_h[row * N..(row + 1) * N], &w_h, EPS));
        }
        assert_close_f16(
            &out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_rms,
            0.003,
            0.003,
            "rms_norm_f16",
        );

        let mut out = api::full(f16::NAN, &[ROWS, N]).sync_on(&stream).unwrap();
        let mut res_out = api::full(f16::NAN, &[ROWS, N]).sync_on(&stream).unwrap();
        // SAFETY: inputs and outputs have matching [ROWS, N] extents and do not alias.
        unsafe {
            add_rms_norm_f16(
                &residual,
                &x,
                &w,
                (&mut out).partition([1, N]),
                (&mut res_out).partition([1, N]),
                value(EPS),
            )
        }
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();
        let combined_h: Vec<f16> = r_h
            .iter()
            .zip(&x_h)
            .map(|(r, v)| f16::from_f32(r.to_f32() + v.to_f32()))
            .collect();
        let expected_combined: Vec<f32> = r_h
            .iter()
            .zip(&x_h)
            .map(|(r, v)| r.to_f32() + v.to_f32())
            .collect();
        let mut expected_add_rms = Vec::with_capacity(ROWS * N);
        for row in 0..ROWS {
            expected_add_rms.extend(cpu_rms_norm_row(
                &combined_h[row * N..(row + 1) * N],
                &w_h,
                EPS,
            ));
        }
        assert_close_f16(
            &out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_add_rms,
            0.003,
            0.003,
            "add_rms_norm_f16 out",
        );
        assert_close_f16(
            &res_out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_combined,
            0.003,
            0.003,
            "add_rms_norm_f16 residual_out",
        );

        const NUM_Q: usize = 4;
        const NUM_K: usize = 2;
        let q_h = f16_values(NUM_Q * N, 7);
        let k_h = f16_values(NUM_K * N, 23);
        let kw_h: Vec<f16> = (0..N)
            .map(|i| f16::from_f32(0.75 + (i % 5) as f32 / 16.0))
            .collect();
        let q = upload(&q_h, &[NUM_Q, N], &stream);
        let k = upload(&k_h, &[NUM_K, N], &stream);
        let kw = upload_1d(&kw_h, &stream);
        let mut qk_out = api::full(f16::NAN, &[NUM_Q + NUM_K, N])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: out has NUM_Q + NUM_K rows matching q and k row counts; disjoint buffers.
        unsafe {
            qk_norm_f16(
                &q,
                &k,
                &w,
                &kw,
                (&mut qk_out).partition([1, N]),
                value(EPS),
                value(NUM_Q as i32),
            )
        }
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();
        let mut expected_qk = Vec::with_capacity((NUM_Q + NUM_K) * N);
        for row in 0..NUM_Q {
            expected_qk.extend(cpu_rms_norm_row(&q_h[row * N..(row + 1) * N], &w_h, EPS));
        }
        for row in 0..NUM_K {
            expected_qk.extend(cpu_rms_norm_row(&k_h[row * N..(row + 1) * N], &kw_h, EPS));
        }
        assert_close_f16(
            &qk_out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_qk,
            0.003,
            0.003,
            "qk_norm_f16",
        );
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn argmax_kernels_match_cpu() {
    on_test_thread(|| {
        const BLOCK: usize = 64;
        const LEN: usize = 150;
        const PADDED: usize = 192;
        const BLOCKS: usize = PADDED / BLOCK;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let mut logits_h = f16_values(PADDED, 5);
        logits_h[17] = f16::from_f32(3.5);
        logits_h[91] = f16::from_f32(7.25);
        logits_h[142] = f16::from_f32(5.0);
        // Out-of-range decoy verifies indices >= LEN are masked out.
        logits_h[160] = f16::from_f32(50.0);

        let logits = upload_1d(&logits_h, &stream);
        let mut block_max = api::full(f32::NAN, &[BLOCKS]).sync_on(&stream).unwrap();
        let mut block_idx = api::zeros::<u32>(&[BLOCKS]).sync_on(&stream).unwrap();
        argmax_blocks_f16(
            &logits,
            (&mut block_max).partition([1]),
            (&mut block_idx).partition([1]),
            value(LEN as i32),
        )
        .generics(vec![BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();

        let block_max = Arc::new(block_max);
        let block_idx = Arc::new(block_idx);
        let host_max = (&block_max).to_host_vec().sync_on(&stream).unwrap();
        let host_idx = (&block_idx).to_host_vec().sync_on(&stream).unwrap();
        assert_close_f32(
            &host_max,
            &[3.5, 7.25, 5.0],
            1e-4,
            1e-4,
            "argmax_blocks_f16",
        );
        assert_eq!(host_idx, [17u32, 91, 142]);

        let mut winner = api::zeros::<u32>(&[1]).sync_on(&stream).unwrap();
        argmax_reduce_blocks_to_u32(
            block_max.clone(),
            block_idx.clone(),
            (&mut winner).partition([1]),
            value(BLOCKS as i32),
        )
        .generics(vec![BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();
        assert_eq!(winner.to_host_vec().sync_on(&stream).unwrap(), [91u32]);

        const K: usize = 64;
        let hidden_h: Vec<f16> = (0..K)
            .map(|i| f16::from_f32(0.25 + (i % 5) as f32 / 16.0))
            .collect();
        let mut weights_h = f16_values(PADDED * K, 9);
        for (row, val) in [(21usize, 1.0f32), (88, 2.0), (133, 1.5), (170, 5.0)] {
            for k in 0..K {
                weights_h[row * K + k] = f16::from_f32(val);
            }
        }
        let weights = upload(&weights_h, &[PADDED, K], &stream);
        let hidden = upload(&hidden_h, &[1, K], &stream);
        let mut lm_max = api::full(f32::NAN, &[BLOCKS]).sync_on(&stream).unwrap();
        let mut lm_idx = api::zeros::<u32>(&[BLOCKS]).sync_on(&stream).unwrap();
        // SAFETY: weights [PADDED, K] covers all 64-row blocks, K=64 is divisible by 32.
        unsafe {
            lm_head_argmax_blocks_f16(
                &weights,
                &hidden,
                (&mut lm_max).partition([1]),
                (&mut lm_idx).partition([1]),
                value(LEN as i32),
            )
        }
        .generics(vec![K.to_string()])
        .sync_on(&stream)
        .unwrap();

        let lm_max = Arc::new(lm_max);
        let lm_idx = Arc::new(lm_idx);
        let lm_max_h = (&lm_max).to_host_vec().sync_on(&stream).unwrap();
        let lm_idx_h = (&lm_idx).to_host_vec().sync_on(&stream).unwrap();
        let mut expected_lm_max = vec![f32::NEG_INFINITY; BLOCKS];
        let mut expected_lm_idx = vec![0u32; BLOCKS];
        for row in 0..LEN {
            let dot: f32 = (0..K)
                .map(|k| weights_h[row * K + k].to_f32() * hidden_h[k].to_f32())
                .sum();
            let b = row / BLOCK;
            if dot > expected_lm_max[b] {
                expected_lm_max[b] = dot;
                expected_lm_idx[b] = row as u32;
            }
        }
        assert_eq!(lm_idx_h, expected_lm_idx);
        assert_close_f32(
            &lm_max_h,
            &expected_lm_max,
            0.01,
            0.002,
            "lm_head_argmax_blocks_f16",
        );

        let mut lm_winner = api::zeros::<u32>(&[1]).sync_on(&stream).unwrap();
        argmax_reduce_blocks_to_u32(
            lm_max,
            lm_idx,
            (&mut lm_winner).partition([1]),
            value(BLOCKS as i32),
        )
        .generics(vec![BLOCK.to_string()])
        .sync_on(&stream)
        .unwrap();
        assert_eq!(lm_winner.to_host_vec().sync_on(&stream).unwrap(), [88u32]);
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn positional_kernels_match_cpu() {
    on_test_thread(|| {
        const SEQ: usize = 3;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const D: usize = 64;
        const HALF_D: usize = D / 2;
        const POS_START: usize = 5;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let inv_freq_h: Vec<f32> = (0..HALF_D)
            .map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / D as f32))
            .collect();
        let q_h = f16_values(SEQ * Q_HEADS * D, 3);
        let k_h = f16_values(SEQ * KV_HEADS * D, 17);
        let inv_freq = upload_1d(&inv_freq_h, &stream);
        let q = upload(&q_h, &[SEQ, Q_HEADS, D], &stream);
        let k = upload(&k_h, &[SEQ, KV_HEADS, D], &stream);
        let pos_dev = upload_1d(&[POS_START as u32], &stream);

        let mut expected_q = Vec::with_capacity(q_h.len());
        for s in 0..SEQ {
            for h in 0..Q_HEADS {
                let off = (s * Q_HEADS + h) * D;
                expected_q.extend(cpu_rope_row(&q_h[off..off + D], &inv_freq_h, POS_START + s));
            }
        }

        let mut out_seq = api::full(f16::NAN, &[SEQ, Q_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        rope_seq_f16(
            &q,
            &inv_freq,
            (&mut out_seq).partition([1, 1, HALF_D]),
            value(POS_START as i32),
        )
        .generics(vec![D.to_string(), HALF_D.to_string()])
        .sync_on(&stream)
        .unwrap();
        assert_close_f16(
            &out_seq.to_host_vec().sync_on(&stream).unwrap(),
            &expected_q,
            0.003,
            0.003,
            "rope_seq_f16",
        );

        let mut out_dyn = api::full(f16::NAN, &[SEQ, Q_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        rope_seq_dynpos_f16(
            &q,
            &inv_freq,
            &pos_dev,
            (&mut out_dyn).partition([1, 1, HALF_D]),
        )
        .generics(vec![D.to_string(), HALF_D.to_string()])
        .sync_on(&stream)
        .unwrap();
        assert_close_f16(
            &out_dyn.to_host_vec().sync_on(&stream).unwrap(),
            &expected_q,
            0.003,
            0.003,
            "rope_seq_dynpos_f16",
        );

        let mut out_qk = api::full(f16::NAN, &[SEQ, Q_HEADS + KV_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: q, k, inv_freq, position_start, and out match [SEQ, Q_HEADS+KV_HEADS, D].
        unsafe {
            qk_rope_dynpos_f16(
                &q,
                &k,
                &inv_freq,
                &pos_dev,
                (&mut out_qk).partition([1, 1, HALF_D]),
                value(Q_HEADS as i32),
            )
        }
        .generics(vec![D.to_string(), HALF_D.to_string(), "1".into()])
        .sync_on(&stream)
        .unwrap();
        let mut expected_qk = Vec::with_capacity(SEQ * (Q_HEADS + KV_HEADS) * D);
        for s in 0..SEQ {
            for h in 0..Q_HEADS {
                let off = (s * Q_HEADS + h) * D;
                expected_qk.extend(cpu_rope_row(&q_h[off..off + D], &inv_freq_h, POS_START + s));
            }
            for h in 0..KV_HEADS {
                let off = (s * KV_HEADS + h) * D;
                expected_qk.extend(cpu_rope_row(&k_h[off..off + D], &inv_freq_h, POS_START + s));
            }
        }
        assert_close_f16(
            &out_qk.to_host_vec().sync_on(&stream).unwrap(),
            &expected_qk,
            0.003,
            0.003,
            "qk_rope_dynpos_f16",
        );

        let single_h = f16_values(Q_HEADS * D, 29);
        let mut single = upload(&single_h, &[Q_HEADS, D], &stream);
        rope_f16(
            (&mut single).partition([1, D]),
            &inv_freq,
            value(POS_START as i32),
        )
        .generics(vec![D.to_string(), HALF_D.to_string()])
        .sync_on(&stream)
        .unwrap();
        let mut expected_single = Vec::with_capacity(Q_HEADS * D);
        for h in 0..Q_HEADS {
            expected_single.extend(cpu_rope_row(
                &single_h[h * D..(h + 1) * D],
                &inv_freq_h,
                POS_START,
            ));
        }
        assert_close_f16(
            &single.to_host_vec().sync_on(&stream).unwrap(),
            &expected_single,
            0.003,
            0.003,
            "rope_f16",
        );
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn kv_cache_kernels_match_cpu() {
    on_test_thread(|| {
        const KV_HEADS: usize = 2;
        const D: usize = 64;
        const BLOCK: usize = 32;
        const BM_S: usize = 16;
        const MAX_SEQ: usize = 48;
        const SEQ_LEN: usize = 20;
        let sentinel = f16::from_f32(-9.0);
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let new_k_h = f16_values(SEQ_LEN * KV_HEADS * D, 1);
        let new_v_h = f16_values(SEQ_LEN * KV_HEADS * D, 15);
        let new_k = upload(&new_k_h, &[SEQ_LEN, KV_HEADS, D], &stream);
        let new_v = upload(&new_v_h, &[SEQ_LEN, KV_HEADS, D], &stream);
        let mut k_cache = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let mut v_cache = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: caches cover [KV_HEADS, MAX_SEQ, D] with MAX_SEQ divisible by BM_S,
        // and position_start == 0 as required by kv_cache_update_seq_f16.
        unsafe {
            kv_cache_update_seq_f16(
                &new_k,
                &new_v,
                (&mut k_cache).partition([1, BM_S, BLOCK]),
                (&mut v_cache).partition([1, BM_S, BLOCK]),
                value(0i32),
                value(SEQ_LEN as i32),
            )
        }
        .generics(vec![D.to_string(), BLOCK.to_string(), BM_S.to_string()])
        .sync_on(&stream)
        .unwrap();
        let k_out = k_cache.to_host_vec().sync_on(&stream).unwrap();
        let v_out = v_cache.to_host_vec().sync_on(&stream).unwrap();
        for h in 0..KV_HEADS {
            for s in 0..MAX_SEQ {
                for d in 0..D {
                    let idx = (h * MAX_SEQ + s) * D + d;
                    if s < SEQ_LEN {
                        let src = (s * KV_HEADS + h) * D + d;
                        assert_eq!(k_out[idx], new_k_h[src], "kv_cache_update_seq_f16 K");
                        assert_eq!(v_out[idx], new_v_h[src], "kv_cache_update_seq_f16 V");
                    } else {
                        assert_eq!(k_out[idx], sentinel, "kv_cache_update_seq_f16 K tail");
                        assert_eq!(v_out[idx], sentinel, "kv_cache_update_seq_f16 V tail");
                    }
                }
            }
        }

        const DYN_MAX_SEQ: usize = 32;
        const DYN_LEN: usize = 3;
        const DYN_POS: usize = 10;
        let dk_h = f16_values(DYN_LEN * KV_HEADS * D, 5);
        let dv_h = f16_values(DYN_LEN * KV_HEADS * D, 21);
        let dk = upload(&dk_h, &[DYN_LEN, KV_HEADS, D], &stream);
        let dv = upload(&dv_h, &[DYN_LEN, KV_HEADS, D], &stream);
        let pos_dev = upload_1d(&[DYN_POS as u32], &stream);
        let mut k_cache = api::full(sentinel, &[KV_HEADS, DYN_MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let mut v_cache = api::full(sentinel, &[KV_HEADS, DYN_MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: DYN_POS + DYN_LEN <= DYN_MAX_SEQ, disjoint contiguous caches.
        unsafe {
            kv_cache_update_seq_dynpos_f16(
                &dk,
                &dv,
                (&mut k_cache).partition([1, DYN_MAX_SEQ, BLOCK]),
                (&mut v_cache).partition([1, DYN_MAX_SEQ, BLOCK]),
                &pos_dev,
                value(DYN_LEN as i32),
            )
        }
        .generics(vec![
            D.to_string(),
            BLOCK.to_string(),
            DYN_MAX_SEQ.to_string(),
        ])
        .sync_on(&stream)
        .unwrap();
        let k_out = k_cache.to_host_vec().sync_on(&stream).unwrap();
        let v_out = v_cache.to_host_vec().sync_on(&stream).unwrap();
        for h in 0..KV_HEADS {
            for s in 0..DYN_MAX_SEQ {
                for d in 0..D {
                    let idx = (h * DYN_MAX_SEQ + s) * D + d;
                    if (DYN_POS..DYN_POS + DYN_LEN).contains(&s) {
                        let src = ((s - DYN_POS) * KV_HEADS + h) * D + d;
                        assert_eq!(k_out[idx], dk_h[src], "kv_cache_update_seq_dynpos_f16 K");
                        assert_eq!(v_out[idx], dv_h[src], "kv_cache_update_seq_dynpos_f16 V");
                    } else {
                        assert_eq!(k_out[idx], sentinel);
                        assert_eq!(v_out[idx], sentinel);
                    }
                }
            }
        }

        const SINGLE_POS: usize = 13;
        let sk_h = f16_values(KV_HEADS * D, 7);
        let sv_h = f16_values(KV_HEADS * D, 25);
        let sk = upload(&sk_h, &[KV_HEADS, D], &stream);
        let sv = upload(&sv_h, &[KV_HEADS, D], &stream);
        let mut k_cache = api::full(sentinel, &[KV_HEADS, DYN_MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let mut v_cache = api::full(sentinel, &[KV_HEADS, DYN_MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        kv_cache_update_f16(
            &sk,
            &sv,
            (&mut k_cache).partition([1, DYN_MAX_SEQ, BLOCK]),
            (&mut v_cache).partition([1, DYN_MAX_SEQ, BLOCK]),
            value(SINGLE_POS as i32),
        )
        .generics(vec![
            D.to_string(),
            BLOCK.to_string(),
            DYN_MAX_SEQ.to_string(),
        ])
        .sync_on(&stream)
        .unwrap();
        let k_out = k_cache.to_host_vec().sync_on(&stream).unwrap();
        let v_out = v_cache.to_host_vec().sync_on(&stream).unwrap();
        for h in 0..KV_HEADS {
            for s in 0..DYN_MAX_SEQ {
                for d in 0..D {
                    let idx = (h * DYN_MAX_SEQ + s) * D + d;
                    if s == SINGLE_POS {
                        assert_eq!(k_out[idx], sk_h[h * D + d], "kv_cache_update_f16 K");
                        assert_eq!(v_out[idx], sv_h[h * D + d], "kv_cache_update_f16 V");
                    } else {
                        assert_eq!(k_out[idx], sentinel);
                        assert_eq!(v_out[idx], sentinel);
                    }
                }
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn attention_seq_and_head_major_kernels_match_cpu() {
    on_test_thread(|| {
        const BM: usize = 16;
        const BN: usize = 32;
        const D: usize = 64;
        const Q_LEN: usize = 32;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const GROUP: usize = Q_HEADS / KV_HEADS;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        let scale_f16 = f16::from_f32(scale);

        let q_h = f16_values(Q_LEN * Q_HEADS * D, 3);
        let q = upload(&q_h, &[Q_LEN, Q_HEADS, D], &stream);

        let kv_len = 40usize;
        let query_start = 8usize;
        let k_h = f16_values(KV_HEADS * kv_len * D, 9);
        let v_h = f16_values(KV_HEADS * kv_len * D, 21);
        let k = upload(&k_h, &[KV_HEADS, kv_len, D], &stream);
        let v = upload(&v_h, &[KV_HEADS, kv_len, D], &stream);

        let expected = cpu_attention_seq(
            &q_h,
            &k_h,
            &v_h,
            Q_LEN,
            Q_HEADS,
            kv_len,
            kv_len,
            D,
            GROUP,
            scale,
            true,
            query_start,
        );
        let mut out = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: Q/K/V/out shapes and group size satisfy flash_attn_causal_seq_f16 contract.
        unsafe {
            flash_attn_causal_seq_f16(
                &q,
                &k,
                &v,
                (&mut out).partition([BM, 1, D]),
                value(scale),
                value(GROUP as i32),
                value(kv_len as i32),
                value(query_start as i32),
            )
        }
        .generics(vec![BM.to_string(), BN.to_string(), D.to_string()])
        .sync_on(&stream)
        .unwrap();
        assert_close_f16(
            &out.to_host_vec().sync_on(&stream).unwrap(),
            &expected,
            0.003,
            0.003,
            "flash_attn_causal_seq_f16",
        );

        let dyn_pos = 37usize;
        let dyn_kv_len = dyn_pos + 1;
        let dyn_cap = 64usize;
        let q_dyn_h = f16_values(BM * Q_HEADS * D, 11);
        let k_dyn_h = f16_values(KV_HEADS * dyn_cap * D, 13);
        let v_dyn_h = f16_values(KV_HEADS * dyn_cap * D, 19);
        let q_dyn = upload(&q_dyn_h, &[BM, Q_HEADS, D], &stream);
        let k_dyn = upload(&k_dyn_h, &[KV_HEADS, dyn_cap, D], &stream);
        let v_dyn = upload(&v_dyn_h, &[KV_HEADS, dyn_cap, D], &stream);
        let pos_dev = upload_1d(&[dyn_pos as u32], &stream);
        let mut out_dyn = api::full(f16::NAN, &[BM, Q_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: k_dyn/v_dyn have capacity >= dyn_pos + 1; out_dyn is disjoint.
        unsafe {
            flash_attn_causal_seq_dynpos_f16(
                &q_dyn,
                &k_dyn,
                &v_dyn,
                (&mut out_dyn).partition([BM, 1, D]),
                value(scale),
                value(GROUP as i32),
                &pos_dev,
            )
        }
        .generics(vec![BM.to_string(), BN.to_string(), D.to_string()])
        .sync_on(&stream)
        .unwrap();
        let expected_dyn = cpu_attention_seq(
            &q_dyn_h, &k_dyn_h, &v_dyn_h, BM, Q_HEADS, dyn_kv_len, dyn_cap, D, GROUP, scale, true,
            dyn_pos,
        );
        assert_close_f16(
            &out_dyn.to_host_vec().sync_on(&stream).unwrap(),
            &expected_dyn,
            0.003,
            0.003,
            "flash_attn_causal_seq_dynpos_f16",
        );

        let q_hm_h = f16_values(Q_HEADS * Q_LEN * D, 7);
        let q_hm = upload(&q_hm_h, &[Q_HEADS, Q_LEN, D], &stream);
        let mut out_hm = api::full(f16::NAN, &[Q_HEADS, Q_LEN, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: head-major Q/out [Q_HEADS, Q_LEN, D] and K/V [KV_HEADS, kv_len, D]
        // satisfy flash_attn_f16's contract.
        unsafe {
            flash_attn_f16(
                &q_hm,
                &k,
                &v,
                (&mut out_hm).partition([1, BM, D]),
                value(scale),
                value(GROUP as i32),
                value(kv_len as i32),
            )
        }
        .generics(vec![BM.to_string(), BN.to_string(), D.to_string()])
        .sync_on(&stream)
        .unwrap();
        let expected_hm = cpu_attention_head_major(
            &q_hm_h, &k_h, &v_h, Q_LEN, Q_HEADS, kv_len, D, GROUP, scale, false, 0,
        );
        assert_close_f16(
            &out_hm.to_host_vec().sync_on(&stream).unwrap(),
            &expected_hm,
            0.003,
            0.003,
            "flash_attn_f16",
        );

        let mut out_hm_causal = api::full(f16::NAN, &[Q_HEADS, Q_LEN, D])
            .sync_on(&stream)
            .unwrap();
        // SAFETY: head-major buffers and nonnegative query_start satisfy flash_attn_causal_f16.
        unsafe {
            flash_attn_causal_f16(
                &q_hm,
                &k,
                &v,
                (&mut out_hm_causal).partition([1, BM, D]),
                value(scale),
                value(GROUP as i32),
                value(kv_len as i32),
                value(query_start as i32),
            )
        }
        .generics(vec![BM.to_string(), BN.to_string(), D.to_string()])
        .sync_on(&stream)
        .unwrap();
        let expected_hm_causal = cpu_attention_head_major(
            &q_hm_h,
            &k_h,
            &v_h,
            Q_LEN,
            Q_HEADS,
            kv_len,
            D,
            GROUP,
            scale,
            true,
            query_start,
        );
        assert_close_f16(
            &out_hm_causal.to_host_vec().sync_on(&stream).unwrap(),
            &expected_hm_causal,
            0.003,
            0.003,
            "flash_attn_causal_f16",
        );

        for (causal, even_k, cur_kv, cur_pos) in [
            (1usize, 0usize, 40usize, 8usize),
            (0, 1, 64, 0),
            (0, 0, 40, 0),
        ] {
            let ck_h = f16_values(KV_HEADS * cur_kv * D, 5);
            let cv_h = f16_values(KV_HEADS * cur_kv * D, 23);
            let ck = upload(&ck_h, &[KV_HEADS, cur_kv, D], &stream);
            let cv = upload(&cv_h, &[KV_HEADS, cur_kv, D], &stream);
            let cpos = upload_1d(&[cur_pos as u32], &stream);
            let mut cout = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                .sync_on(&stream)
                .unwrap();
            // SAFETY: contiguous Q/K/V/out match BM/BN/D and EVEN_K matches cur_kv % BN == 0.
            unsafe {
                fmha_causal(
                    &q,
                    &ck,
                    &cv,
                    (&mut cout).partition([BM, 1, D]),
                    value(scale_f16),
                    value(GROUP as i32),
                    &cpos,
                )
            }
            .generics([BM, BN, D, causal, even_k].map(|v| v.to_string()).to_vec())
            .sync_on(&stream)
            .unwrap();
            let expected_fmha = cpu_attention_seq(
                &q_h,
                &ck_h,
                &cv_h,
                Q_LEN,
                Q_HEADS,
                cur_kv,
                cur_kv,
                D,
                GROUP,
                scale_f16.to_f32(),
                causal == 1,
                cur_pos,
            );
            assert_close_f16(
                &cout.to_host_vec().sync_on(&stream).unwrap(),
                &expected_fmha,
                0.003,
                0.003,
                &format!("fmha_causal causal={causal} kv_len={cur_kv}"),
            );
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn attention_prefill_and_decode_split_kernels_match_cpu() {
    on_test_thread(|| {
        const BM: usize = 16;
        const BN: usize = 32;
        const D: usize = 64;
        const Q_LEN: usize = 32;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const GROUP: usize = Q_HEADS / KV_HEADS;
        const M_EFF: usize = BM * GROUP;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let scale = 1.0 / (D as f32).sqrt();
        let scale_f16 = f16::from_f32(scale);

        let q_h = f16_values(Q_LEN * Q_HEADS * D, 3);
        let q = upload(&q_h, &[Q_LEN, Q_HEADS, D], &stream);

        for (causal, even_k, kv_len, query_start) in [
            (1usize, 0usize, 40usize, 8usize),
            (0, 1, 64, 0),
            (0, 0, 40, 0),
        ] {
            let k_h = f16_values(KV_HEADS * kv_len * D, 9);
            let v_h = f16_values(KV_HEADS * kv_len * D, 21);
            let k = upload(&k_h, &[KV_HEADS, kv_len, D], &stream);
            let v = upload(&v_h, &[KV_HEADS, kv_len, D], &stream);
            let expected = cpu_attention_seq(
                &q_h,
                &k_h,
                &v_h,
                Q_LEN,
                Q_HEADS,
                kv_len,
                kv_len,
                D,
                GROUP,
                scale,
                causal == 1,
                query_start,
            );

            let mut out_p = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                .sync_on(&stream)
                .unwrap();
            // SAFETY: Q/K/V/out are contiguous, disjoint, and EVEN_K matches kv_len % BN == 0.
            unsafe {
                fmha_prefill_causal(
                    &q,
                    &k,
                    &v,
                    (&mut out_p).partition([BM, 1, D]),
                    value(scale),
                    value(GROUP as i32),
                    value(kv_len as i32),
                    value(query_start as i32),
                )
            }
            .generics(
                [BM, BN, D, causal, even_k, 1]
                    .map(|v| v.to_string())
                    .to_vec(),
            )
            .sync_on(&stream)
            .unwrap();
            assert_close_f16(
                &out_p.to_host_vec().sync_on(&stream).unwrap(),
                &expected,
                0.003,
                0.003,
                &format!("fmha_prefill_causal causal={causal} kv_len={kv_len}"),
            );

            let mut out_gqa = api::full(f16::NAN, &[Q_LEN, Q_HEADS, D])
                .sync_on(&stream)
                .unwrap();
            // SAFETY: GROUP == query_group_size, M_EFF == BM * GROUP, disjoint contiguous tensors.
            unsafe {
                fmha_prefill_gqa(
                    &q,
                    &k,
                    &v,
                    (&mut out_gqa).partition([BM, GROUP, D]),
                    value(scale),
                    value(GROUP as i32),
                    value(kv_len as i32),
                    value(query_start as i32),
                )
            }
            .generics(
                [BM, BN, D, GROUP, M_EFF, causal, even_k, 1]
                    .map(|v| v.to_string())
                    .to_vec(),
            )
            .sync_on(&stream)
            .unwrap();
            assert_close_f16(
                &out_gqa.to_host_vec().sync_on(&stream).unwrap(),
                &expected,
                0.003,
                0.003,
                &format!("fmha_prefill_gqa causal={causal} kv_len={kv_len}"),
            );
        }

        const DEC_GROUP: usize = 4;
        const DEC_KV_HEADS: usize = 2;
        const DEC_SPLITS: usize = 4;
        const DEC_NS_GROUP: usize = DEC_SPLITS * DEC_GROUP;
        const DEC_CHUNK_D: usize = 32;
        const DEC_CAP: usize = 128;

        let q_dec_h = f16_values(DEC_KV_HEADS * DEC_GROUP * D, 5);
        let k_dec_h = f16_values(DEC_KV_HEADS * DEC_CAP * D, 13);
        let v_dec_h = f16_values(DEC_KV_HEADS * DEC_CAP * D, 27);
        let q_dec = upload(&q_dec_h, &[DEC_KV_HEADS, DEC_GROUP, D], &stream);
        let k_dec = upload(&k_dec_h, &[DEC_KV_HEADS, DEC_CAP, D], &stream);
        let v_dec = upload(&v_dec_h, &[DEC_KV_HEADS, DEC_CAP, D], &stream);

        // Both s_kv=100 (all splits active + partial tail) and s_kv=40 (empty splits).
        for s_kv in [100usize, 40] {
            let pos_dev = upload_1d(&[(s_kv - 1) as u32], &stream);
            let mut att_partial = api::full(f16::NAN, &[DEC_KV_HEADS, DEC_NS_GROUP, D])
                .sync_on(&stream)
                .unwrap();
            let mut lse_partial = api::full(f32::NAN, &[DEC_KV_HEADS, DEC_NS_GROUP])
                .sync_on(&stream)
                .unwrap();
            // SAFETY: scratch tensors cover [DEC_KV_HEADS, DEC_SPLITS * DEC_GROUP, ...],
            // and s_kv <= DEC_CAP.
            unsafe {
                fmha_decode_gqa_split(
                    &q_dec,
                    &k_dec,
                    &v_dec,
                    (&mut att_partial).partition([1, DEC_GROUP, D]),
                    (&mut lse_partial).partition([1, DEC_GROUP]),
                    value(scale_f16),
                    &pos_dev,
                )
            }
            .generics(
                [DEC_GROUP, BN, D, DEC_SPLITS, 1]
                    .map(|v| v.to_string())
                    .to_vec(),
            )
            .sync_on(&stream)
            .unwrap();

            let mut out_dec = api::full(f16::NAN, &[DEC_KV_HEADS, DEC_GROUP, D])
                .sync_on(&stream)
                .unwrap();
            // SAFETY: split producer completed above on the same stream; merge chunks cover D.
            unsafe {
                splitk_reduce_merge(
                    &att_partial,
                    &lse_partial,
                    (&mut out_dec).partition([1, DEC_GROUP, DEC_CHUNK_D]),
                )
            }
            .generics(
                [DEC_GROUP, D, DEC_CHUNK_D, DEC_SPLITS, DEC_NS_GROUP, 1]
                    .map(|v| v.to_string())
                    .to_vec(),
            )
            .sync_on(&stream)
            .unwrap();

            let expected_dec = cpu_attention_seq(
                &q_dec_h,
                &k_dec_h,
                &v_dec_h,
                1,
                DEC_KV_HEADS * DEC_GROUP,
                s_kv,
                DEC_CAP,
                D,
                DEC_GROUP,
                scale_f16.to_f32(),
                false,
                0,
            );
            assert_close_f16(
                &out_dec.to_host_vec().sync_on(&stream).unwrap(),
                &expected_dec,
                0.004,
                0.004,
                "fmha_decode_gqa_split + splitk_reduce_merge",
            );
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn experimental_group_gemm_f16_nt_desc_matches_cpu() {
    on_test_thread(|| {
        const BM: usize = 16;
        const BN: usize = 16;
        const BK: usize = 32;
        const NUM_SM: usize = 4;
        let groups = [
            (16usize, 16usize, 32usize),
            (16, 32, 32),
            (32, 16, 64),
            (32, 32, 32),
        ];
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let mut a_bufs = Vec::with_capacity(groups.len());
        let mut b_bufs = Vec::with_capacity(groups.len());
        let mut c_bufs = Vec::with_capacity(groups.len());
        let mut a_hosts = Vec::with_capacity(groups.len());
        let mut b_hosts = Vec::with_capacity(groups.len());
        let mut a_ptrs_h = Vec::with_capacity(groups.len());
        let mut b_ptrs_h = Vec::with_capacity(groups.len());
        let mut c_ptrs_h = Vec::with_capacity(groups.len());
        let mut a_metas_h = Vec::with_capacity(groups.len() * 8);
        let mut b_metas_h = Vec::with_capacity(groups.len() * 8);
        let mut c_metas_h = Vec::with_capacity(groups.len() * 8);

        for (g, &(m, n, k)) in groups.iter().enumerate() {
            let ah = f16_values(m * k, 3 + g * 7);
            let bh = f16_values(k * n, 11 + g * 5);
            let a = upload(&ah, &[m, k], &stream);
            let b = upload(&bh, &[k, n], &stream);
            let c = api::full(f16::NAN, &[m, n]).sync_on(&stream).unwrap();
            a_ptrs_h.push(a.device_pointer().cu_deviceptr() as i64);
            b_ptrs_h.push(b.device_pointer().cu_deviceptr() as i64);
            c_ptrs_h.push(c.device_pointer().cu_deviceptr() as i64);
            a_metas_h.extend_from_slice(&[m as i32, k as i32, k as i32, 0, 0, 0, 0, 0]);
            b_metas_h.extend_from_slice(&[k as i32, n as i32, n as i32, 0, 0, 0, 0, 0]);
            c_metas_h.extend_from_slice(&[m as i32, n as i32, n as i32, 0, 0, 0, 0, 0]);
            a_hosts.push(ah);
            b_hosts.push(bh);
            a_bufs.push(a);
            b_bufs.push(b);
            c_bufs.push(c);
        }

        let a_ptrs = upload_1d(&a_ptrs_h, &stream);
        let b_ptrs = upload_1d(&b_ptrs_h, &stream);
        let c_ptrs = upload_1d(&c_ptrs_h, &stream);
        let a_metas = upload(&a_metas_h, &[groups.len(), 8], &stream);
        let b_metas = upload(&b_metas_h, &[groups.len(), 8], &stream);
        let c_metas = upload(&c_metas_h, &[groups.len(), 8], &stream);

        // SAFETY: all group device buffers outlive this synchronized launch, pointers are
        // 16-byte aligned, all M/N/K are multiples of 16, and outputs do not alias inputs.
        unsafe {
            group_gemm_f16_nt_desc(
                &a_ptrs,
                &b_ptrs,
                &c_ptrs,
                &a_metas,
                &b_metas,
                &c_metas,
                value(groups.len() as i32),
            )
        }
        .generics([BM, BN, BK, NUM_SM].map(|v| v.to_string()).to_vec())
        .grid((NUM_SM as u32, 1, 1))
        .sync_on(&stream)
        .unwrap();
        drop((a_bufs, b_bufs));

        for (g, ((&(m, n, k), c), (ah, bh))) in groups
            .iter()
            .zip(c_bufs)
            .zip(a_hosts.iter().zip(&b_hosts))
            .enumerate()
        {
            let mut expected = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    expected[row * n + col] = (0..k)
                        .map(|kk| ah[row * k + kk].to_f32() * bh[kk * n + col].to_f32())
                        .sum();
                }
            }
            let actual = c.to_host_vec().sync_on(&stream).unwrap();
            assert_close_f16(
                &actual,
                &expected,
                0.005,
                0.005,
                &format!("group_gemm_f16_nt_desc group={g}"),
            );
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn experimental_kvbm_roundtrip_matches_cpu() {
    on_test_thread(|| {
        const NUM_BLOCKS: usize = 2;
        const NH: usize = 2;
        const NL: usize = 2;
        const NO: usize = 2;
        const NT: usize = 32;
        const HD: usize = 64;
        const TILE_T: usize = 16;
        const TILE_D: usize = 32;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        for (stacked_layout, contiguous_layout) in [
            (StackedLayout::Nhd, ContiguousLayout::Universal),
            (StackedLayout::Hnd, ContiguousLayout::Universal),
            (StackedLayout::Hnd, ContiguousLayout::OperationalHnd),
        ] {
            let num_chunks = NUM_BLOCKS * NL * NO;
            let chunk_elems = NT * NH * HD;
            let block_elems = NH * NL * NO * NT * HD;

            let mut stacked_hosts = Vec::with_capacity(num_chunks);
            let mut stacked_bufs = Vec::with_capacity(num_chunks);
            let mut stacked_ptrs_h = Vec::with_capacity(num_chunks);
            for chunk in 0..num_chunks {
                let data = f16_values(chunk_elems, 5 + chunk * 13);
                let buf = upload_1d(&data, &stream);
                stacked_ptrs_h.push(buf.device_pointer().cu_deviceptr() as i64);
                stacked_hosts.push(data);
                stacked_bufs.push(buf);
            }

            let mut contig_bufs = Vec::with_capacity(NUM_BLOCKS);
            let mut contig_ptrs_h = Vec::with_capacity(NUM_BLOCKS);
            for _ in 0..NUM_BLOCKS {
                let buf = api::full(f16::NAN, &[block_elems])
                    .sync_on(&stream)
                    .unwrap();
                contig_ptrs_h.push(buf.device_pointer().cu_deviceptr() as i64);
                contig_bufs.push(buf);
            }

            let stacked_ptrs = upload_1d(&stacked_ptrs_h, &stream);
            let contig_ptrs = upload_1d(&contig_ptrs_h, &stream);
            let grid = (1u32, (NT / TILE_T) as u32, (HD / TILE_D) as u32);

            // SAFETY: all stacked and contiguous buffers are 16-byte aligned, disjoint,
            // sized for the full [NUM_BLOCKS, NH, NL, NO, NT, HD] extents, and outlive the launch.
            unsafe {
                copy_stacked_to_contiguous_f16(
                    value(NUM_BLOCKS as i32),
                    &stacked_ptrs,
                    &contig_ptrs,
                    value(NH as i32),
                    value(NL as i32),
                    value(NO as i32),
                    value(NT as i32),
                    value(HD as i32),
                )
            }
            .generics(stacked_to_contiguous_f16_generics(
                stacked_layout,
                contiguous_layout,
                TILE_T,
                TILE_D,
            ))
            .grid(grid)
            .sync_on(&stream)
            .unwrap();
            drop(stacked_bufs);

            let contig_arcs: Vec<Arc<Tensor<f16>>> =
                contig_bufs.into_iter().map(Arc::new).collect();
            for block in 0..NUM_BLOCKS {
                let actual = (&contig_arcs[block])
                    .to_host_vec()
                    .sync_on(&stream)
                    .unwrap();
                for h in 0..NH {
                    for l in 0..NL {
                        for o in 0..NO {
                            let chunk = (block * NL + l) * NO + o;
                            for t in 0..NT {
                                for d in 0..HD {
                                    let s_idx = match stacked_layout {
                                        StackedLayout::Nhd => (t * NH + h) * HD + d,
                                        StackedLayout::Hnd => (h * NT + t) * HD + d,
                                    };
                                    let c_idx = match contiguous_layout {
                                        ContiguousLayout::Universal => {
                                            ((((h * NL + l) * NO + o) * NT) + t) * HD + d
                                        }
                                        ContiguousLayout::OperationalHnd => {
                                            ((((l * NO + o) * NH + h) * NT) + t) * HD + d
                                        }
                                        ContiguousLayout::OperationalNhd => unreachable!(),
                                    };
                                    assert_eq!(
                                        actual[c_idx], stacked_hosts[chunk][s_idx],
                                        "copy_stacked_to_contiguous_f16 \
                                         {stacked_layout:?}->{contiguous_layout:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }

            let mut restored_bufs = Vec::with_capacity(num_chunks);
            let mut restored_ptrs_h = Vec::with_capacity(num_chunks);
            for _ in 0..num_chunks {
                let buf = api::full(f16::NAN, &[chunk_elems])
                    .sync_on(&stream)
                    .unwrap();
                restored_ptrs_h.push(buf.device_pointer().cu_deviceptr() as i64);
                restored_bufs.push(buf);
            }
            let restored_ptrs = upload_1d(&restored_ptrs_h, &stream);

            // SAFETY: contig_arcs and restored_bufs are disjoint, aligned, properly sized,
            // and remain alive across the synchronized launch.
            unsafe {
                copy_contiguous_to_stacked_f16(
                    value(NUM_BLOCKS as i32),
                    &restored_ptrs,
                    &contig_ptrs,
                    value(NH as i32),
                    value(NL as i32),
                    value(NO as i32),
                    value(NT as i32),
                    value(HD as i32),
                )
            }
            .generics(contiguous_to_stacked_f16_generics(
                stacked_layout,
                contiguous_layout,
                TILE_T,
                TILE_D,
            ))
            .grid(grid)
            .sync_on(&stream)
            .unwrap();
            drop(contig_arcs);

            for (chunk, buf) in restored_bufs.into_iter().enumerate() {
                let actual = buf.to_host_vec().sync_on(&stream).unwrap();
                assert_eq!(
                    actual, stacked_hosts[chunk],
                    "copy_contiguous_to_stacked_f16 \
                     {contiguous_layout:?}->{stacked_layout:?} chunk={chunk}"
                );
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn experimental_add_rms_norm_decode_raw_f16_matches_cpu() {
    on_test_thread(|| {
        const N: usize = 64;
        const BLOCK: usize = 32;
        const EPS: f32 = 1e-5;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let r_h = f16_values(N, 3);
        let x_h = f16_values(N, 17);
        let w_h: Vec<f16> = (0..N)
            .map(|i| f16::from_f32(0.5 + (i % 7) as f32 / 16.0))
            .collect();
        let residual = upload(&r_h, &[1, N], &stream);
        let x = upload(&x_h, &[1, N], &stream);
        let w = upload_1d(&w_h, &stream);
        let out = api::full(f16::NAN, &[1, N]).sync_on(&stream).unwrap();
        let res_out = api::full(f16::NAN, &[1, N]).sync_on(&stream).unwrap();

        // SAFETY: all five CUDA allocations are 16-byte aligned, disjoint, cover [1, N] / [N],
        // and outlive this synchronized single-block launch.
        unsafe {
            add_rms_norm_decode_raw_f16(
                residual.device_pointer(),
                x.device_pointer(),
                w.device_pointer(),
                out.device_pointer(),
                res_out.device_pointer(),
                value(EPS),
            )
        }
        .generics(vec![N.to_string(), BLOCK.to_string()])
        .grid((1, 1, 1))
        .sync_on(&stream)
        .unwrap();

        let combined_h: Vec<f16> = r_h
            .iter()
            .zip(&x_h)
            .map(|(r, v)| f16::from_f32(r.to_f32() + v.to_f32()))
            .collect();
        let expected_combined: Vec<f32> = r_h
            .iter()
            .zip(&x_h)
            .map(|(r, v)| r.to_f32() + v.to_f32())
            .collect();
        let expected_norm = cpu_rms_norm_row(&combined_h, &w_h, EPS);
        assert_close_f16(
            &out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_norm,
            0.003,
            0.003,
            "add_rms_norm_decode_raw_f16 out",
        );
        assert_close_f16(
            &res_out.to_host_vec().sync_on(&stream).unwrap(),
            &expected_combined,
            0.003,
            0.003,
            "add_rms_norm_decode_raw_f16 residual_out",
        );
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn experimental_attention_decode_kernel_grouped_matches_cpu() {
    on_test_thread(|| {
        const B: usize = 2;
        const H_KV: usize = 2;
        const GROUP: usize = 4;
        const D: usize = 64;
        const TILE_N: usize = 32;
        const KV_LEN_PER_SPLIT: usize = 64;
        const NUM_SPLITS: usize = 4;
        const S_KV_CAP: usize = KV_LEN_PER_SPLIT * NUM_SPLITS;
        const S_KV: usize = 150;
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();
        let scale = 1.0 / (D as f32).sqrt();

        let q_h = f16_values(B * H_KV * GROUP * D, 3);
        let k_h = f16_values(B * H_KV * S_KV_CAP * D, 11);
        let v_h = f16_values(B * H_KV * S_KV_CAP * D, 23);
        let q = upload(&q_h, &[B, H_KV, GROUP, D], &stream);
        let k = upload(&k_h, &[B, H_KV, S_KV_CAP, D], &stream);
        let v = upload(&v_h, &[B, H_KV, S_KV_CAP, D], &stream);
        let att = api::full(f16::NAN, &[B, H_KV, GROUP, NUM_SPLITS, D])
            .sync_on(&stream)
            .unwrap();
        let lse = api::full(f32::NAN, &[B, H_KV, GROUP, NUM_SPLITS])
            .sync_on(&stream)
            .unwrap();
        let s_kv_dev = upload_1d(&[S_KV as i32], &stream);

        let q_str2 = D as i32;
        let q_str1 = (GROUP * D) as i32;
        let q_str0 = (H_KV * GROUP * D) as i32;
        let kv_str2 = D as i32;
        let kv_str1 = (S_KV_CAP * D) as i32;
        let kv_str0 = (H_KV * S_KV_CAP * D) as i32;
        let att_str3 = D as i32;
        let att_str2 = (NUM_SPLITS * D) as i32;
        let att_str1 = (GROUP * NUM_SPLITS * D) as i32;
        let att_str0 = (H_KV * GROUP * NUM_SPLITS * D) as i32;
        let lse_str2 = NUM_SPLITS as i32;
        let lse_str1 = (GROUP * NUM_SPLITS) as i32;
        let lse_str0 = (H_KV * GROUP * NUM_SPLITS) as i32;

        // SAFETY: all device pointers are 16-byte aligned, disjoint, match the declared
        // shapes and strides (satisfying all divisibility assumptions), and outlive the launch.
        unsafe {
            attention_decode_kernel_grouped(
                q.device_pointer(),
                value(B as i32),
                value(H_KV as i32),
                value(GROUP as i32),
                value(D as i32),
                value(q_str0),
                value(q_str1),
                value(q_str2),
                k.device_pointer(),
                value(B as i32),
                value(H_KV as i32),
                value(S_KV_CAP as i32),
                value(D as i32),
                value(kv_str0),
                value(kv_str1),
                value(kv_str2),
                v.device_pointer(),
                value(B as i32),
                value(H_KV as i32),
                value(S_KV_CAP as i32),
                value(D as i32),
                value(kv_str0),
                value(kv_str1),
                value(kv_str2),
                att.device_pointer(),
                value(B as i32),
                value(H_KV as i32),
                value(GROUP as i32),
                value(NUM_SPLITS as i32),
                value(D as i32),
                value(att_str0),
                value(att_str1),
                value(att_str2),
                value(att_str3),
                lse.device_pointer(),
                value(B as i32),
                value(H_KV as i32),
                value(GROUP as i32),
                value(NUM_SPLITS as i32),
                value(lse_str0),
                value(lse_str1),
                value(lse_str2),
                value(scale),
                s_kv_dev.device_pointer(),
            )
        }
        .generics(vec![
            "f16".into(),
            D.to_string(),
            TILE_N.to_string(),
            KV_LEN_PER_SPLIT.to_string(),
            GROUP.to_string(),
            GROUP.to_string(),
            NUM_SPLITS.to_string(),
        ])
        .grid((B as u32, H_KV as u32, NUM_SPLITS as u32))
        .sync_on(&stream)
        .unwrap();

        let att_h = att.to_host_vec().sync_on(&stream).unwrap();
        let lse_h = lse.to_host_vec().sync_on(&stream).unwrap();

        for b in 0..B {
            for h in 0..H_KV {
                let kv_base = (b * H_KV + h) * S_KV_CAP * D;
                for g in 0..GROUP {
                    let q_base = ((b * H_KV + h) * GROUP + g) * D;
                    let scores: Vec<f32> = (0..S_KV)
                        .map(|key| {
                            (0..D)
                                .map(|d| {
                                    q_h[q_base + d].to_f32() * k_h[kv_base + key * D + d].to_f32()
                                })
                                .sum::<f32>()
                                * scale
                        })
                        .collect();
                    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let w: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum_w: f32 = w.iter().sum();

                    let lse_base = ((b * H_KV + h) * GROUP + g) * NUM_SPLITS;
                    for split in 0..NUM_SPLITS {
                        let label = format!(
                            "attention_decode_kernel_grouped b={b} h={h} g={g} split={split}"
                        );
                        let att_start = (lse_base + split) * D;
                        let actual_att = &att_h[att_start..att_start + D];
                        let actual_lse = lse_h[lse_base + split];
                        let start = split * KV_LEN_PER_SPLIT;
                        if start >= S_KV {
                            assert_eq!(actual_lse, f32::NEG_INFINITY, "{label} LSE");
                            assert_close_f16(actual_att, &[0.0; D], 0.0, 0.0, &label);
                            continue;
                        }

                        let end = (start + KV_LEN_PER_SPLIT).min(S_KV);
                        let split_scores = &scores[start..end];
                        let max_score = split_scores
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        let weights: Vec<f32> = split_scores
                            .iter()
                            .map(|score| (score - max_score).exp())
                            .collect();
                        let sum_weights: f32 = weights.iter().sum();
                        let expected_lse =
                            max_score * std::f32::consts::LOG2_E + sum_weights.log2();
                        assert!(
                            actual_lse.is_finite() && (actual_lse - expected_lse).abs() <= 0.002,
                            "{label} LSE: {actual_lse} != {expected_lse}"
                        );
                        let expected_att: [f32; D] = std::array::from_fn(|d| {
                            weights
                                .iter()
                                .enumerate()
                                .map(|(offset, weight)| {
                                    weight * v_h[kv_base + (start + offset) * D + d].to_f32()
                                })
                                .sum::<f32>()
                                / sum_weights
                        });
                        assert_close_f16(actual_att, &expected_att, 0.003, 0.003, &label);
                    }

                    let max_lse = (0..NUM_SPLITS)
                        .map(|s| lse_h[lse_base + s])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let split_w: Vec<f32> = (0..NUM_SPLITS)
                        .map(|s| (lse_h[lse_base + s] - max_lse).exp2())
                        .collect();
                    let split_w_sum: f32 = split_w.iter().sum();

                    for d in 0..D {
                        let expected: f32 = w
                            .iter()
                            .enumerate()
                            .map(|(key, &wt)| wt * v_h[kv_base + key * D + d].to_f32())
                            .sum::<f32>()
                            / sum_w;
                        let merged: f32 = (0..NUM_SPLITS)
                            .map(|s| {
                                let att_idx =
                                    ((((b * H_KV + h) * GROUP + g) * NUM_SPLITS) + s) * D + d;
                                split_w[s] * att_h[att_idx].to_f32()
                            })
                            .sum::<f32>()
                            / split_w_sum;
                        assert!(
                            merged.is_finite() && (merged - expected).abs() < 0.005,
                            "attention_decode_kernel_grouped b={b} h={h} g={g} d={d}: \
                             {merged} != {expected}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
#[ignore = "requires a CUDA GPU and Tile IR assembler; run via run_gpu_tests.sh"]
fn experimental_fused_transformer_raw_f16_matches_cpu() {
    on_test_thread(|| {
        const D: usize = 64;
        const HALF_D: usize = D / 2;
        const MAX_SEQ: usize = 32;
        const SEQ_LEN: usize = 4;
        const Q_HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const POS_START: usize = 6;
        const EPS: f32 = 1e-5;
        let sentinel = f16::from_f32(-9.0);
        let context = Context::new(0).unwrap();
        let stream = context.new_stream().unwrap();

        let qw_h: Vec<f16> = (0..D)
            .map(|i| f16::from_f32(0.5 + (i % 7) as f32 / 16.0))
            .collect();
        let kw_h: Vec<f16> = (0..D)
            .map(|i| f16::from_f32(0.75 + (i % 5) as f32 / 16.0))
            .collect();
        let inv_freq_h: Vec<f32> = (0..HALF_D)
            .map(|i| 10_000.0f32.powf(-(2.0 * i as f32) / D as f32))
            .collect();
        let qw = upload_1d(&qw_h, &stream);
        let kw = upload_1d(&kw_h, &stream);
        let inv_freq = upload_1d(&inv_freq_h, &stream);

        let q_h = f16_values(SEQ_LEN * Q_HEADS * D, 3);
        let k_h = f16_values(SEQ_LEN * KV_HEADS * D, 13);
        let v_h = f16_values(SEQ_LEN * KV_HEADS * D, 23);
        let q = upload(&q_h, &[SEQ_LEN, Q_HEADS, D], &stream);
        let k = upload(&k_h, &[SEQ_LEN, KV_HEADS, D], &stream);
        let v = upload(&v_h, &[SEQ_LEN, KV_HEADS, D], &stream);
        let q_out = api::full(f16::NAN, &[SEQ_LEN, Q_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        let k_cache = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let v_cache = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();

        // SAFETY: all pointers are 16-byte aligned, disjoint, cover declared shapes with
        // POS_START + SEQ_LEN <= MAX_SEQ, and outlive the synchronized launch.
        unsafe {
            qk_norm_rope_kv_prefill_raw_f16(
                q.device_pointer(),
                k.device_pointer(),
                v.device_pointer(),
                qw.device_pointer(),
                kw.device_pointer(),
                inv_freq.device_pointer(),
                q_out.device_pointer(),
                k_cache.device_pointer(),
                v_cache.device_pointer(),
                value(EPS),
                value(POS_START as i32),
                value(SEQ_LEN as i32),
                value(Q_HEADS as i32),
                value(KV_HEADS as i32),
            )
        }
        .generics(vec![D.to_string(), HALF_D.to_string(), MAX_SEQ.to_string()])
        .grid((SEQ_LEN as u32, (Q_HEADS + KV_HEADS) as u32, 1))
        .sync_on(&stream)
        .unwrap();

        let q_out_h = q_out.to_host_vec().sync_on(&stream).unwrap();
        let k_cache_h = k_cache.to_host_vec().sync_on(&stream).unwrap();
        let v_cache_h = v_cache.to_host_vec().sync_on(&stream).unwrap();

        let mut expected_q = Vec::with_capacity(q_h.len());
        for s in 0..SEQ_LEN {
            for h in 0..Q_HEADS {
                let off = (s * Q_HEADS + h) * D;
                let normed = cpu_rms_norm_row(&q_h[off..off + D], &qw_h, EPS);
                expected_q.extend(cpu_rope_row(&normed, &inv_freq_h, POS_START + s));
            }
        }
        assert_close_f16(
            &q_out_h,
            &expected_q,
            0.004,
            0.004,
            "qk_norm_rope_kv_prefill_raw_f16 q_out",
        );

        for h in 0..KV_HEADS {
            for s in 0..MAX_SEQ {
                let cache_off = (h * MAX_SEQ + s) * D;
                if (POS_START..POS_START + SEQ_LEN).contains(&s) {
                    let src_s = s - POS_START;
                    let src_off = (src_s * KV_HEADS + h) * D;
                    let normed = cpu_rms_norm_row(&k_h[src_off..src_off + D], &kw_h, EPS);
                    let expected_k = cpu_rope_row(&normed, &inv_freq_h, s);
                    assert_close_f16(
                        &k_cache_h[cache_off..cache_off + D],
                        &expected_k,
                        0.004,
                        0.004,
                        "qk_norm_rope_kv_prefill_raw_f16 k_cache",
                    );
                    assert_eq!(
                        &v_cache_h[cache_off..cache_off + D],
                        &v_h[src_off..src_off + D]
                    );
                } else {
                    for d in 0..D {
                        assert_eq!(k_cache_h[cache_off + d], sentinel);
                        assert_eq!(v_cache_h[cache_off + d], sentinel);
                    }
                }
            }
        }

        const DEC_POS: usize = 11;
        let qkv_h = f16_values((Q_HEADS + 2 * KV_HEADS) * D, 7);
        let qkv = upload_1d(&qkv_h, &stream);
        let q_out_dec = api::full(f16::NAN, &[Q_HEADS + KV_HEADS, D])
            .sync_on(&stream)
            .unwrap();
        let k_cache_dec = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let v_cache_dec = api::full(sentinel, &[KV_HEADS, MAX_SEQ, D])
            .sync_on(&stream)
            .unwrap();
        let pos_dev = upload_1d(&[DEC_POS as u32], &stream);

        // SAFETY: qkv holds [Q | K | V], outputs are disjoint 16-byte aligned allocations
        // with DEC_POS < MAX_SEQ, and all buffers outlive this synchronized launch.
        unsafe {
            qk_norm_rope_kv_decode_raw_f16(
                qkv.device_pointer(),
                qw.device_pointer(),
                kw.device_pointer(),
                inv_freq.device_pointer(),
                q_out_dec.device_pointer(),
                k_cache_dec.device_pointer(),
                v_cache_dec.device_pointer(),
                &pos_dev,
                value(EPS),
                value(Q_HEADS as i32),
                value(KV_HEADS as i32),
            )
        }
        .generics(vec![D.to_string(), HALF_D.to_string(), MAX_SEQ.to_string()])
        .grid(((Q_HEADS + KV_HEADS) as u32, 2, 1))
        .sync_on(&stream)
        .unwrap();

        let q_out_dec_h = q_out_dec.to_host_vec().sync_on(&stream).unwrap();
        let k_cache_dec_h = k_cache_dec.to_host_vec().sync_on(&stream).unwrap();
        let v_cache_dec_h = v_cache_dec.to_host_vec().sync_on(&stream).unwrap();

        for h in 0..Q_HEADS {
            let off = h * D;
            let normed = cpu_rms_norm_row(&qkv_h[off..off + D], &qw_h, EPS);
            let expected = cpu_rope_row(&normed, &inv_freq_h, DEC_POS);
            assert_close_f16(
                &q_out_dec_h[off..off + D],
                &expected,
                0.004,
                0.004,
                "qk_norm_rope_kv_decode_raw_f16 q_out",
            );
        }

        let k_base = Q_HEADS * D;
        let v_base = (Q_HEADS + KV_HEADS) * D;
        for h in 0..KV_HEADS {
            for s in 0..MAX_SEQ {
                let cache_off = (h * MAX_SEQ + s) * D;
                if s == DEC_POS {
                    let k_off = k_base + h * D;
                    let v_off = v_base + h * D;
                    let normed = cpu_rms_norm_row(&qkv_h[k_off..k_off + D], &kw_h, EPS);
                    let expected_k = cpu_rope_row(&normed, &inv_freq_h, DEC_POS);
                    assert_close_f16(
                        &k_cache_dec_h[cache_off..cache_off + D],
                        &expected_k,
                        0.004,
                        0.004,
                        "qk_norm_rope_kv_decode_raw_f16 k_cache",
                    );
                    assert_eq!(
                        &v_cache_dec_h[cache_off..cache_off + D],
                        &qkv_h[v_off..v_off + D]
                    );
                } else {
                    for d in 0..D {
                        assert_eq!(k_cache_dec_h[cache_off + d], sentinel);
                        assert_eq!(v_cache_dec_h[cache_off + d], sentinel);
                    }
                }
            }
        }
    });
}
