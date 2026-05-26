import torch
from model import Qwen3ForCausalLM, Qwen3Config


def test_model():
    print("Testing Qwen3 MoE model...")
    
    config = Qwen3Config(
        vocab_size=151936,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=512,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    
    model = Qwen3ForCausalLM(config)
    model.eval()
    
    batch_size = 2
    seq_length = 32
    
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones_like(input_ids)
    
    print(f"Input shape: {input_ids.shape}")
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
            output_router_logits=True,
        )
    
    loss = outputs['loss']
    logits = outputs['logits']
    router_logits = outputs['router_logits']
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Logits shape: {logits.shape}")
    print(f"Number of layers with router logits: {len(router_logits)}")
    if router_logits:
        print(f"Router logits shape: {router_logits[0].shape}")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")
    
    print("Test passed!")


if __name__ == "__main__":
    test_model()
