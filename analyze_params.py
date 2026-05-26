import torch
from model import Qwen3ForCausalLM, Qwen3Config, Qwen3Attention, Qwen3MLP, Qwen3MoE, Qwen3DecoderLayer, RMSNorm

def count_model_parameters():
    config = Qwen3Config()
    
    print("=" * 70)
    print("Qwen3 MoE 模型各部分参数量分析")
    print("=" * 70)
    print(f"\n模型配置:")
    print(f"  - vocab_size: {config.vocab_size}")
    print(f"  - hidden_size: {config.hidden_size}")
    print(f"  - intermediate_size: {config.intermediate_size}")
    print(f"  - num_hidden_layers: {config.num_hidden_layers}")
    print(f"  - num_attention_heads: {config.num_attention_heads}")
    print(f"  - num_key_value_heads: {config.num_key_value_heads}")
    print(f"  - num_local_experts: {config.num_local_experts}")
    print(f"  - num_experts_per_tok: {config.num_experts_per_tok}")
    
    print("\n" + "=" * 70)
    print("各层参数量详情")
    print("=" * 70)
    
    # 1. Embedding
    embed_layer = torch.nn.Embedding(config.vocab_size, config.hidden_size)
    embed_params = sum(p.numel() for p in embed_layer.parameters())
    print(f"\n1. Embedding 层 (vocab_size={config.vocab_size}, hidden_size={config.hidden_size})")
    print(f"   参数量: {embed_params:,}")
    
    # 2. RMSNorm per layer
    rmsnorm = RMSNorm(config.hidden_size)
    rmsnorm_params = sum(p.numel() for p in rmsnorm.parameters())
    print(f"\n2. RMSNorm 层")
    print(f"   参数量: {rmsnorm_params:,} (weight)")
    
    # 3. Attention per layer
    attn = Qwen3Attention(config, layer_idx=0)
    attn_params = sum(p.numel() for p in attn.parameters())
    print(f"\n3. Attention 层 (多头注意力)")
    print(f"   参数量: {attn_params:,}")
    
    q_proj_params = sum(p.numel() for p in attn.q_proj.parameters())
    k_proj_params = sum(p.numel() for p in attn.k_proj.parameters())
    v_proj_params = sum(p.numel() for p in attn.v_proj.parameters())
    o_proj_params = sum(p.numel() for p in attn.o_proj.parameters())
    print(f"   - Q_proj: {q_proj_params:,}")
    print(f"   - K_proj: {k_proj_params:,}")
    print(f"   - V_proj: {v_proj_params:,}")
    print(f"   - O_proj: {o_proj_params:,}")
    
    # 4. Single MLP Expert
    mlp = Qwen3MLP(config)
    mlp_params = sum(p.numel() for p in mlp.parameters())
    print(f"\n4. 单个 MLP Expert (SwiGLU)")
    print(f"   参数量: {mlp_params:,}")
    gate_proj = sum(p.numel() for p in mlp.gate_proj.parameters())
    up_proj = sum(p.numel() for p in mlp.up_proj.parameters())
    down_proj = sum(p.numel() for p in mlp.down_proj.parameters())
    print(f"   - gate_proj: {gate_proj:,}")
    print(f"   - up_proj: {up_proj:,}")
    print(f"   - down_proj: {down_proj:,}")
    
    # 5. MoE Layer (8 experts + router)
    moe = Qwen3MoE(config)
    moe_params = sum(p.numel() for p in moe.parameters())
    print(f"\n5. MoE 层 ({config.num_local_experts}个专家 + Router)")
    print(f"   参数量: {moe_params:,}")
    expert_params = sum(p.numel() for p in moe.experts.parameters())
    gate_params = sum(p.numel() for p in moe.gate.parameters())
    print(f"   - {config.num_local_experts}个专家: {expert_params:,}")
    print(f"   - Router gate: {gate_params:,}")
    
    # 6. Decoder Layer
    decoder = Qwen3DecoderLayer(config, layer_idx=0)
    decoder_params = sum(p.numel() for p in decoder.parameters())
    print(f"\n6. Decoder Layer (包含 Attention + MoE + 2个Norm)")
    print(f"   参数量: {decoder_params:,}")
    print(f"   - self_attn: {sum(p.numel() for p in decoder.self_attn.parameters()):,}")
    print(f"   - mlp (MoE): {sum(p.numel() for p in decoder.mlp.parameters()):,}")
    print(f"   - input_layernorm: {sum(p.numel() for p in decoder.input_layernorm.parameters()):,}")
    print(f"   - post_attention_layernorm: {sum(p.numel() for p in decoder.post_attention_layernorm.parameters()):,}")
    
    # Final Norm
    final_norm = RMSNorm(config.hidden_size)
    final_norm_params = sum(p.numel() for p in final_norm.parameters())
    
    # LM Head
    lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    lm_head_params = sum(p.numel() for p in lm_head.parameters())
    
    print("\n" + "=" * 70)
    print("总参数量汇总")
    print("=" * 70)
    
    total_embed = embed_params
    total_layers = decoder_params * config.num_hidden_layers
    total_final_norm = final_norm_params
    total_lm_head = lm_head_params
    
    total = total_embed + total_layers + total_final_norm + total_lm_head
    
    print(f"\n组件                     参数量          占比")
    print("-" * 70)
    print(f"Embedding 层       {total_embed:>15,}   {total_embed/total*100:>6.2f}%")
    print(f"{config.num_hidden_layers}层 Decoder   {total_layers:>15,}   {total_layers/total*100:>6.2f}%")
    print(f"Final Norm         {total_final_norm:>15,}   {total_final_norm/total*100:>6.2f}%")
    print(f"LM Head            {total_lm_head:>15,}   {total_lm_head/total*100:>6.2f}%")
    print("-" * 70)
    print(f"总计               {total:>15,}   100.00%")
    
    print(f"\n实际激活参数 (每token):")
    attn_activated = attn_params
    moe_activated = mlp_params * config.num_experts_per_tok
    activated_per_layer = attn_activated + moe_activated
    print(f"  - Attention: {attn_activated:,}")
    print(f"  - MoE ({config.num_experts_per_tok}个专家): {moe_activated:,}")
    print(f"  - 每层激活: {activated_per_layer:,}")
    
    activated_total = total_embed + activated_per_layer * config.num_hidden_layers + total_final_norm + total_lm_head
    print(f"  - 总激活参数: {activated_total:,} ({activated_total/1e9:.2f}B)")
    
    model = Qwen3ForCausalLM(config)
    actual_total = sum(p.numel() for p in model.parameters())
    print(f"\n验证 - 模型实际总参数量: {actual_total:,} ({actual_total/1e9:.2f}B)")

if __name__ == "__main__":
    count_model_parameters()
