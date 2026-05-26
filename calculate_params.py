import torch
from model import Qwen3ForCausalLM, Qwen3Config

def count_parameters():
    print("=" * 60)
    print("Qwen3 MoE 参数量分析")
    print("=" * 60)
    
    # 标准 Qwen3 MoE 配置 (类似 Qwen3-8B)
    config_small = Qwen3Config(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=5632,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=16,
        num_local_experts=8,
        num_experts_per_tok=2,
    )
    
    # 计算 Embedding 层
    embed_params = config_small.vocab_size * config_small.hidden_size
    print(f"\n1. Embedding 层: {embed_params:,} 参数")
    
    # 计算 Attention 参数
    q_params = config_small.hidden_size * (config_small.num_attention_heads * (config_small.hidden_size // config_small.num_attention_heads))
    k_params = config_small.hidden_size * (config_small.num_key_value_heads * (config_small.hidden_size // config_small.num_attention_heads))
    v_params = config_small.hidden_size * (config_small.num_key_value_heads * (config_small.hidden_size // config_small.num_attention_heads))
    o_params = (config_small.num_attention_heads * (config_small.hidden_size // config_small.num_attention_heads)) * config_small.hidden_size
    attn_per_layer = q_params + k_params + v_params + o_params
    print(f"\n2. 每层 Attention 参数: {attn_per_layer:,}")
    print(f"   - Q_proj: {q_params:,}")
    print(f"   - K_proj: {k_params:,}")
    print(f"   - V_proj: {v_params:,}")
    print(f"   - O_proj: {o_params:,}")
    
    # 计算每个 Expert 的 MLP 参数
    gate_proj = config_small.hidden_size * config_small.intermediate_size
    up_proj = config_small.hidden_size * config_small.intermediate_size
    down_proj = config_small.intermediate_size * config_small.hidden_size
    mlp_per_expert = gate_proj + up_proj + down_proj
    print(f"\n3. 每个 Expert MLP 参数: {mlp_per_expert:,}")
    print(f"   - gate_proj: {gate_proj:,}")
    print(f"   - up_proj: {up_proj:,}")
    print(f"   - down_proj: {down_proj:,}")
    
    # 计算 MoE 层参数（8个专家 + router）
    moe_params = (mlp_per_expert * config_small.num_local_experts) + (config_small.hidden_size * config_small.num_local_experts)
    print(f"\n4. MoE 层参数 (8个专家): {moe_params:,}")
    print(f"   - 8个 Expert MLP: {mlp_per_expert * config_small.num_local_experts:,}")
    print(f"   - Router gate: {config_small.hidden_size * config_small.num_local_experts:,}")
    
    # 计算每层其他参数（LayerNorm）
    norm_per_layer = 2 * config_small.hidden_size  # input_layernorm + post_attention_layernorm
    print(f"\n5. 每层 Norm 参数: {norm_per_layer:,}")
    
    # 每层总参数量
    params_per_layer = attn_per_layer + moe_params + norm_per_layer
    print(f"\n6. 每层总参数量: {params_per_layer:,}")
    
    # 总模型参数量
    total_params = embed_params + (params_per_layer * config_small.num_hidden_layers) + config_small.hidden_size  # + final_norm
    print(f"\n" + "=" * 60)
    print(f"总参数量汇总:")
    print(f"=" * 60)
    print(f"- Embedding: {embed_params:,}")
    print(f"- 24层 x {params_per_layer:,} = {params_per_layer * config_small.num_hidden_layers:,}")
    print(f"- Final Norm: {config_small.hidden_size:,}")
    print(f"- LM Head: {config_small.vocab_size * config_small.hidden_size:,}")
    print(f"\n总计 (不含 embedding tied): {total_params + config_small.vocab_size * config_small.hidden_size:,}")
    
    print(f"\n" + "=" * 60)
    print(f"实际模型参数量 (使用小配置测试):")
    print(f"=" * 60)
    model = Qwen3ForCausalLM(config_small)
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,} ({total/1e9:.2f}B)")
    
    # MoE 激活参数量
    activated_params = embed_params + (attn_per_layer + mlp_per_expert * 2 + norm_per_layer) * config_small.num_hidden_layers + config_small.hidden_size + config_small.vocab_size * config_small.hidden_size
    print(f"\n注: 每个 token 实际激活的参数量约为: {mlp_per_expert * 2 + attn_per_layer + norm_per_layer:,}")

if __name__ == "__main__":
    count_parameters()
