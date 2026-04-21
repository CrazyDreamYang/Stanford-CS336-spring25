import torch

from cs336_scaling.model import BasicsTransformerLM


def test_forward_shape():
    model = BasicsTransformerLM(
        vocab_size=256,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
    )
    x = torch.randint(0, 256, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 256)


def test_generate_smoke():
    model = BasicsTransformerLM(
        vocab_size=256,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
    )
    prompt = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    new_tokens = model.generate(prompt, max_new_tokens=3, top_k=8)
    assert new_tokens.ndim == 2
    assert 1 <= new_tokens.shape[1] <= 3


def test_num_params_excludes_embeddings():
    model = BasicsTransformerLM(
        vocab_size=256,
        context_length=8,
        d_model=16,
        num_layers=2,
        num_heads=4,
        d_ff=32,
    )
    total_params = model.get_num_params(non_embedding=False)
    non_embedding_params = model.get_num_params(non_embedding=True)
    assert total_params > non_embedding_params > 0
