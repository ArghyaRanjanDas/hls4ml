#ifndef NNET_HEPT_ATTENTION_H_
#define NNET_HEPT_ATTENTION_H_

#include "nnet_common.h"
#include "nnet_helpers.h"
#include "nnet_hept_layernorm_stream.h"
#include "nnet_qkv_stream.h"
#include "nnet_e2lsh_stream.h"
#include "nnet_hept_clone_stream.h"
#include "hls_stream.h"

namespace nnet {

template <
    class input_T, class coords_T, class combined_shift_T, class result_T,
    class norm_out_T, class prepare_qk_T, class combined_shift_out_T,
    class sorted_index_T, class batched_index_select_out_T,
    class qkv_res_out_denom_T, class qkv_res_out_so_T,
    class batched_index_select_unsort_out_o_T, class batched_index_select_unsort_out_logits_T,
    class o_divide_logits_out_T,
    class CONFIG_LN, class CONFIG_QKV, class CONFIG_E2LSH
>
void hept_attention(
    hls::stream<input_T>              x[CONFIG_LN::embed_dim * CONFIG_LN::par_factor],
    hls::stream<coords_T>             coords[CONFIG_QKV::coords_dim * CONFIG_QKV::par_factor],
    hls::stream<combined_shift_T>     combined_shifts[CONFIG_E2LSH::num_head * CONFIG_E2LSH::num_hashes * CONFIG_E2LSH::par_factor_sort],
    hls::stream<result_T>             out[CONFIG_LN::embed_dim * CONFIG_LN::par_factor],
    // Weights
    typename CONFIG_LN::scale_t       layer_norm_weight[CONFIG_LN::embed_dim],
    typename CONFIG_LN::bias_t        layer_norm_bias[CONFIG_LN::embed_dim],
    typename CONFIG_QKV::weight_t     q_weight[CONFIG_QKV::dim_per_head * CONFIG_LN::embed_dim * CONFIG_QKV::num_head],
    typename CONFIG_QKV::weight_t     k_weight[CONFIG_QKV::dim_per_head * CONFIG_LN::embed_dim * CONFIG_QKV::num_head],
    typename CONFIG_QKV::weight_t     v_weight[CONFIG_QKV::dim_per_head * CONFIG_LN::embed_dim * CONFIG_QKV::num_head],
    typename CONFIG_QKV::weight_t     sqrt_w[CONFIG_QKV::coords_dim * CONFIG_QKV::num_head],
    typename CONFIG_E2LSH::weight_t   alpha[(CONFIG_E2LSH::dim_per_head + CONFIG_E2LSH::coords_dim) * CONFIG_E2LSH::num_hashes * CONFIG_E2LSH::num_head],
    typename CONFIG_QKV::weight_t     out_linear_weight[CONFIG_E2LSH::dim_per_head * CONFIG_E2LSH::dim_per_head * CONFIG_E2LSH::num_head],
    typename CONFIG_QKV::weight_t     out_linear_bias[CONFIG_LN::embed_dim]
) {
    #pragma HLS DATAFLOW

    // Constants for readability
    static const unsigned SEQ_LEN = CONFIG_LN::seq_len;
    static const unsigned EMBED_DIM = CONFIG_LN::embed_dim;
    static const unsigned NUM_HEAD = CONFIG_QKV::num_head;
    static const unsigned DIM_PER_HEAD = CONFIG_QKV::dim_per_head;
    static const unsigned COORDS_DIM = CONFIG_QKV::coords_dim;
    static const unsigned NUM_HASHES = CONFIG_E2LSH::num_hashes;
    static const unsigned PAR_FACTOR = CONFIG_LN::par_factor;
    static const unsigned PAR_FACTOR_SORT = CONFIG_E2LSH::par_factor_sort;
    static const unsigned NH = NUM_HEAD * NUM_HASHES; // total hash functions
    static const unsigned QK_DIM = DIM_PER_HEAD + COORDS_DIM;

    // ========================================
    // 1. Layer Normalization
    // ========================================
    hls::stream<norm_out_T> layernorm_out[PAR_FACTOR * EMBED_DIM];
    #pragma HLS STREAM variable=layernorm_out depth=SEQ_LEN/PAR_FACTOR
    nnet::LayerNormalize<input_T, norm_out_T, CONFIG_LN>(x, layernorm_out, layer_norm_weight, layer_norm_bias);

    // ========================================
    // 2. QKV Projection with coordinate augmentation
    // ========================================
    hls::stream<prepare_qk_T> q_hat[QK_DIM * NUM_HEAD * PAR_FACTOR];
    hls::stream<prepare_qk_T> q_hat_1[QK_DIM * NUM_HEAD * PAR_FACTOR];
    hls::stream<prepare_qk_T> q_hat_2[QK_DIM * NUM_HEAD * PAR_FACTOR];
    #pragma HLS STREAM variable=q_hat depth=SEQ_LEN/PAR_FACTOR
    #pragma HLS STREAM variable=q_hat_1 depth=SEQ_LEN/PAR_FACTOR
    #pragma HLS STREAM variable=q_hat_2 depth=SEQ_LEN/PAR_FACTOR

    hls::stream<prepare_qk_T> k_hat[QK_DIM * NUM_HEAD * PAR_FACTOR];
    hls::stream<prepare_qk_T> k_hat_1[QK_DIM * NUM_HEAD * PAR_FACTOR];
    hls::stream<prepare_qk_T> k_hat_2[QK_DIM * NUM_HEAD * PAR_FACTOR];
    #pragma HLS STREAM variable=k_hat depth=SEQ_LEN/PAR_FACTOR
    #pragma HLS STREAM variable=k_hat_1 depth=SEQ_LEN/PAR_FACTOR
    #pragma HLS STREAM variable=k_hat_2 depth=SEQ_LEN/PAR_FACTOR

    hls::stream<prepare_qk_T> v[DIM_PER_HEAD * NUM_HEAD * PAR_FACTOR];
    #pragma HLS STREAM variable=v depth=SEQ_LEN/PAR_FACTOR

    nnet::compute_qkv_pre_qk_merged<norm_out_T, coords_T, prepare_qk_T, CONFIG_QKV>(
        layernorm_out, coords, q_hat, k_hat, v, q_weight, k_weight, v_weight, sqrt_w);

    // ========================================
    // 3. Clone Q and K streams
    // ========================================
    nnet::clone_stream<prepare_qk_T, prepare_qk_T, QK_DIM * NUM_HEAD * SEQ_LEN, QK_DIM * NUM_HEAD * PAR_FACTOR>(
        q_hat, q_hat_1, q_hat_2);
    nnet::clone_stream<prepare_qk_T, prepare_qk_T, QK_DIM * NUM_HEAD * SEQ_LEN, QK_DIM * NUM_HEAD * PAR_FACTOR>(
        k_hat, k_hat_1, k_hat_2);

    // ========================================
    // 4. LSH mapping with combined shifts
    // ========================================
    hls::stream<combined_shift_out_T> q_hashed_combined[NH][PAR_FACTOR_SORT];
    hls::stream<combined_shift_out_T> k_hashed_combined[NH][PAR_FACTOR_SORT];
    #pragma HLS STREAM variable=q_hashed_combined depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=k_hashed_combined depth=SEQ_LEN/PAR_FACTOR_SORT

    nnet::lsh_mapping_combined_shift<prepare_qk_T, combined_shift_T, combined_shift_out_T, CONFIG_E2LSH>(
        q_hat_1, k_hat_1, combined_shifts, q_hashed_combined, k_hashed_combined, alpha);

    // ========================================
    // 5. Bucket sort for each hash function
    // ========================================
    hls::stream<sorted_index_T> q_hashed_index[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> q_hashed_index_1[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> q_hashed_index_2[NH][PAR_FACTOR_SORT];
    #pragma HLS STREAM variable=q_hashed_index depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=q_hashed_index_1 depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=q_hashed_index_2 depth=SEQ_LEN/PAR_FACTOR_SORT

    hls::stream<sorted_index_T> k_hashed_index[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> k_hashed_index_1[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> k_hashed_index_2[NH][PAR_FACTOR_SORT];
    #pragma HLS STREAM variable=k_hashed_index depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=k_hashed_index_1 depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=k_hashed_index_2 depth=SEQ_LEN/PAR_FACTOR_SORT

    hls::stream<sorted_index_T> rev_q_hashed_index[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> rev_q_hashed_index_1[NH][PAR_FACTOR_SORT];
    hls::stream<sorted_index_T> rev_q_hashed_index_2[NH][PAR_FACTOR_SORT];
    #pragma HLS STREAM variable=rev_q_hashed_index depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=rev_q_hashed_index_1 depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=rev_q_hashed_index_2 depth=SEQ_LEN/PAR_FACTOR_SORT

    // Bucket sort Q and K
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::bucket_sort_single<combined_shift_out_T, sorted_index_T, CONFIG_E2LSH>(
            q_hashed_combined[i], q_hashed_index[i]);
    }
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::bucket_sort_single<combined_shift_out_T, sorted_index_T, CONFIG_E2LSH>(
            k_hashed_combined[i], k_hashed_index[i]);
    }

    // Clone sorted indices for Q
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::clone_stream<sorted_index_T, sorted_index_T, SEQ_LEN, PAR_FACTOR_SORT>(
            q_hashed_index[i], q_hashed_index_1[i], q_hashed_index_2[i]);
    }

    // Clone sorted indices for K
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::clone_stream<sorted_index_T, sorted_index_T, SEQ_LEN, PAR_FACTOR_SORT>(
            k_hashed_index[i], k_hashed_index_1[i], k_hashed_index_2[i]);
    }

    // ========================================
    // 6. Invert permutation for unsort
    // ========================================
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::invert_permutation_single<sorted_index_T, sorted_index_T, CONFIG_E2LSH>(
            q_hashed_index_1[i], rev_q_hashed_index[i]);
    }

    // Clone inverted permutation indices
    for (int i = 0; i < NH; i++) {
        #pragma HLS UNROLL
        nnet::clone_stream<sorted_index_T, sorted_index_T, SEQ_LEN, PAR_FACTOR_SORT>(
            rev_q_hashed_index[i], rev_q_hashed_index_1[i], rev_q_hashed_index_2[i]);
    }

    // ========================================
    // 7. Batched index select (gather sorted elements)
    // ========================================
    hls::stream<batched_index_select_out_T> batched_q[NH][PAR_FACTOR_SORT * QK_DIM];
    hls::stream<batched_index_select_out_T> batched_k[NH][PAR_FACTOR_SORT * QK_DIM];
    hls::stream<batched_index_select_out_T> batched_v[NH][PAR_FACTOR_SORT * DIM_PER_HEAD];
    #pragma HLS STREAM variable=batched_q depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=batched_k depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=batched_v depth=SEQ_LEN/PAR_FACTOR_SORT

    nnet::batched_index_select<sorted_index_T, prepare_qk_T, batched_index_select_out_T, CONFIG_E2LSH>(
        q_hashed_index_2, q_hat_2, batched_q);
    nnet::batched_index_select<sorted_index_T, prepare_qk_T, batched_index_select_out_T, CONFIG_E2LSH>(
        k_hashed_index_1, k_hat_2, batched_k);
    nnet::batched_index_select_2<sorted_index_T, prepare_qk_T, batched_index_select_out_T, CONFIG_E2LSH>(
        k_hashed_index_2, v, batched_v);

    // ========================================
    // 8. QKV resolution (compute attention)
    // ========================================
    hls::stream<qkv_res_out_denom_T> denom[NH][PAR_FACTOR_SORT];
    hls::stream<qkv_res_out_so_T> so[NH][PAR_FACTOR_SORT * DIM_PER_HEAD];
    #pragma HLS STREAM variable=denom depth=SEQ_LEN/PAR_FACTOR_SORT
    #pragma HLS STREAM variable=so depth=SEQ_LEN/PAR_FACTOR_SORT

    nnet::qkv_res<batched_index_select_out_T, qkv_res_out_denom_T, qkv_res_out_so_T, CONFIG_E2LSH>(
        batched_q, batched_k, batched_v, denom, so);

    // ========================================
    // 9. Unsort results back to original order
    // ========================================
    hls::stream<batched_index_select_unsort_out_o_T> o[NUM_HEAD * DIM_PER_HEAD * PAR_FACTOR];
    hls::stream<batched_index_select_unsort_out_logits_T> logits[NUM_HEAD * PAR_FACTOR];
    #pragma HLS STREAM variable=o depth=SEQ_LEN/PAR_FACTOR
    #pragma HLS STREAM variable=logits depth=SEQ_LEN/PAR_FACTOR

    // Unsort output and logits per head
    for (int h = 0; h < NUM_HEAD; h++) {
        #pragma HLS UNROLL
        nnet::batched_index_select_unsort_o_num_hash<sorted_index_T, qkv_res_out_so_T,
            batched_index_select_unsort_out_o_T, CONFIG_E2LSH>(
            &rev_q_hashed_index_1[h * NUM_HASHES],
            &so[h * NUM_HASHES],
            &o[h * DIM_PER_HEAD * PAR_FACTOR]);
    }
    for (int h = 0; h < NUM_HEAD; h++) {
        #pragma HLS UNROLL
        nnet::batched_index_select_unsort_logits_num_hash<sorted_index_T, qkv_res_out_denom_T,
            batched_index_select_unsort_out_logits_T, CONFIG_E2LSH>(
            &rev_q_hashed_index_2[h * NUM_HASHES],
            &denom[h * NUM_HASHES],
            &logits[h * PAR_FACTOR]);
    }

    // ========================================
    // 10. Divide output by logits (normalize attention)
    // ========================================
    hls::stream<o_divide_logits_out_T> o_div_logits[NUM_HEAD * DIM_PER_HEAD * PAR_FACTOR];
    #pragma HLS STREAM variable=o_div_logits depth=SEQ_LEN/PAR_FACTOR

    nnet::o_divide_logits<batched_index_select_unsort_out_o_T, batched_index_select_unsort_out_logits_T,
        o_divide_logits_out_T, CONFIG_E2LSH>(o, logits, o_div_logits);

    // ========================================
    // 11. Output linear projection
    // ========================================
    nnet::out_linear<o_divide_logits_out_T, result_T, CONFIG_E2LSH>(
        o_div_logits, out, out_linear_weight, out_linear_bias);
}

} // namespace nnet

#endif
