from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.model.layers import HEPTAttention

# HEPT Attention templates

hept_config_template = """struct config{index}_layernorm : nnet::hept_layernorm_config {{
    static const unsigned seq_len = {seq_len};
    static const unsigned embed_dim = {embed_dim};
    typedef {norm_sum_sqr} sum_sqr_t;
    typedef {norm_mean} mean_t;
    typedef {norm_sum} sum_t;
    typedef {all_weight} bias_t;
    typedef {all_weight} scale_t;
    typedef {norm_accum} accum_t;
    static const unsigned inv_sqrt_table_size = {inv_sqrt_table_size};
    static const unsigned inv_sqrt_range = {inv_sqrt_range};
    static const unsigned par_factor = {par_factor};
}};

struct config{index}_qkv : nnet::qkv_config {{
    static const unsigned seq_len = {seq_len};
    static const unsigned num_head = {num_head};
    static const unsigned dim_per_head = {dim_per_head};
    static const unsigned num_w_per_dist = {num_w_per_dist};
    typedef {all_weight} weight_t;
    typedef {all_layers_accum} accum_t;
    static const unsigned coords_dim = {coords_dim};
    static const unsigned par_factor = {par_factor};
}};

struct config{index}_e2lsh : nnet::e2lsh_config {{
    static const unsigned seq_len      = {seq_len};
    static const unsigned num_head     = {num_head};
    static const unsigned dim_per_head = {dim_per_head};
    static const unsigned num_hashes   = {num_hashes};
    typedef {all_weight} weight_t;
    typedef {all_layers_accum} accum_t;
    typedef {e2lsh_exp_table} exp_table_t;
    static const unsigned exp_table_size = {exp_table_size};
    static const unsigned exp_range      = {exp_range};
    typedef {hash_mul_accum} hash_mul_accum_t;
    static const unsigned coords_dim   = {coords_dim};
    static const unsigned block_size   = {block_size};

    static const unsigned inter_reuse_factor = {inter_reuse_factor};
    static const unsigned qkv_reuse_factor = {qkv_reuse_factor};
    static const unsigned par_factor = {par_factor};
    static const unsigned par_factor_sort = {par_factor_sort};

    // Tile config
    static const unsigned num_tiles = num_head;
    static const unsigned qk_tile_size = dim_per_head + coords_dim;
    static const unsigned v_tile_size = dim_per_head;
    static const unsigned elem_bits = {prepare_qk}::width;

    typedef ap_uint<elem_bits> elem_bits_t;
    typedef ap_uint<elem_bits * qk_tile_size> qk_tile_wide_t;
    typedef ap_uint<elem_bits * v_tile_size> v_tile_wide_t;

    // unsort tile config
    static const unsigned unsort_o_tile_size = dim_per_head;
    static const unsigned unsort_o_elem_bits = {prepare_qk}::width;

    typedef ap_uint<unsort_o_elem_bits> unsort_o_elem_bits_t;
    typedef ap_uint<unsort_o_elem_bits * unsort_o_tile_size> unsort_o_tile_wide_t;

    static const unsigned unsort_logits_tile_size = num_hashes * num_head;
    static const unsigned unsort_logits_elem_bits = {prepare_qk}::width;

    typedef ap_uint<unsort_logits_elem_bits> unsort_logits_elem_bits_t;
    typedef ap_uint<unsort_logits_elem_bits * unsort_logits_tile_size> unsort_logits_tile_wide_t;
}};
"""

hept_function_template = (
    'nnet::hept_attention<{input_t}, {coords_t}, {combined_shift_t}, {output_t}, '
    '{norm_out_t}, {prepare_qk_t}, {combined_shift_out_t}, '
    '{sorted_index_t}, {batched_index_select_out_t}, '
    '{qkv_res_out_denom_t}, {qkv_res_out_so_t}, '
    '{unsort_out_o_t}, {unsort_out_logits_t}, '
    '{o_divide_logits_out_t}, '
    'config{index}_layernorm, config{index}_qkv, config{index}_e2lsh>'
    '({input}, {coords}, {combined_shifts}, {output}, '
    '{layer_norm_weight}, {layer_norm_bias}, '
    '{q_weight}, {k_weight}, {v_weight}, {sqrt_w}, {alpha}, '
    '{out_linear_weight}, {out_linear_bias});'
)

hept_include_list = [
    'nnet_utils/nnet_hept_attention.h',
]


class HEPTAttentionConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(HEPTAttention)
        self.template = hept_config_template

    def format(self, node):
        params = self._default_config_params(node)

        # Architecture dimensions
        params['seq_len'] = node.get_attr('seq_len')
        params['embed_dim'] = node.get_attr('embed_dim')
        params['num_head'] = node.get_attr('num_head')
        params['dim_per_head'] = node.get_attr('dim_per_head')
        params['num_hashes'] = node.get_attr('num_hashes')
        params['coords_dim'] = node.get_attr('coords_dim')
        params['block_size'] = node.get_attr('block_size')
        params['num_w_per_dist'] = node.get_attr('num_w_per_dist')

        # Parallelism factors
        params['par_factor'] = node.get_attr('par_factor')
        params['par_factor_sort'] = node.get_attr('par_factor_sort')
        params['inter_reuse_factor'] = node.get_attr('inter_reuse_factor')
        params['qkv_reuse_factor'] = node.get_attr('qkv_reuse_factor')

        # LayerNorm config
        params['inv_sqrt_table_size'] = node.get_attr('inv_sqrt_table_size')
        params['inv_sqrt_range'] = node.get_attr('inv_sqrt_range')

        # E2LSH config
        params['exp_table_size'] = node.get_attr('exp_table_size')
        params['exp_range'] = node.get_attr('exp_range')

        # Type names
        params['norm_accum'] = node.get_attr('norm_accum_t').name
        params['all_weight'] = node.get_attr('all_weight_t').name
        params['all_layers_accum'] = node.get_attr('all_layers_accum_t').name
        params['e2lsh_exp_table'] = node.get_attr('e2lsh_exp_table_t').name
        params['hash_mul_accum'] = node.get_attr('hash_mul_accum_t').name
        params['norm_sum'] = node.get_attr('norm_sum_t').name
        params['norm_sum_sqr'] = node.get_attr('norm_sum_sqr_t').name
        params['norm_mean'] = node.get_attr('norm_mean_t').name
        params['prepare_qk'] = node.get_attr('prepare_qk_t').name

        return self.template.format(**params)


class HEPTAttentionFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(HEPTAttention, include_header=hept_include_list)
        self.template = hept_function_template

    def format(self, node):
        params = self._default_function_params(node)

        # I/O variables - 3 inputs, 1 output
        x_var = node.get_input_variable(node.inputs[0])
        coords_var = node.get_input_variable(node.inputs[1])
        shifts_var = node.get_input_variable(node.inputs[2])

        params['input_t'] = x_var.type.name
        params['input'] = x_var.name
        params['coords_t'] = coords_var.type.name
        params['coords'] = coords_var.name
        params['combined_shift_t'] = shifts_var.type.name
        params['combined_shifts'] = shifts_var.name

        # Intermediate type names
        params['norm_out_t'] = node.get_attr('norm_out_t').name
        params['prepare_qk_t'] = node.get_attr('prepare_qk_t').name
        params['combined_shift_out_t'] = node.get_attr('combined_shift_out_t').name
        params['sorted_index_t'] = node.get_attr('sorted_index_t').name
        params['batched_index_select_out_t'] = node.get_attr('batched_index_select_out_t').name
        params['qkv_res_out_denom_t'] = node.get_attr('qkv_res_out_denom_t').name
        params['qkv_res_out_so_t'] = node.get_attr('qkv_res_out_so_t').name
        params['unsort_out_o_t'] = node.get_attr('unsort_out_o_t').name
        params['unsort_out_logits_t'] = node.get_attr('unsort_out_logits_t').name
        params['o_divide_logits_out_t'] = node.get_attr('o_divide_logits_out_t').name

        # Weight variable names
        params['layer_norm_weight'] = node.get_weights('layer_norm_weight').name
        params['layer_norm_bias'] = node.get_weights('layer_norm_bias').name
        params['q_weight'] = node.get_weights('q_weight').name
        params['k_weight'] = node.get_weights('k_weight').name
        params['v_weight'] = node.get_weights('v_weight').name
        params['sqrt_w'] = node.get_weights('sqrt_w').name
        params['alpha'] = node.get_weights('alpha').name
        params['out_linear_weight'] = node.get_weights('out_linear_weight').name
        params['out_linear_bias'] = node.get_weights('out_linear_bias').name

        return self.template.format(**params)
