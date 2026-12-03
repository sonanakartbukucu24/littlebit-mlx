"""Step 1 (MLX): random tiny Llama / Qwen3 / Phi-3 models in HF layout, float32."""
import json, sys
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.utils import _get_classes

out = Path(sys.argv[1])
CONFIGS = {
    "llama": dict(model_type="llama", hidden_size=256, intermediate_size=704, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=512, rms_norm_eps=1e-5,
                  rope_theta=10000.0, tie_word_embeddings=False, max_position_embeddings=512),
    "qwen3": dict(model_type="qwen3", hidden_size=256, intermediate_size=640, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=64, vocab_size=512, rms_norm_eps=1e-6,
                  rope_theta=1e6, tie_word_embeddings=True, max_position_embeddings=512),
    "phi3": dict(model_type="phi3", hidden_size=256, intermediate_size=576, num_hidden_layers=2,
                 num_attention_heads=4, num_key_value_heads=2, vocab_size=512, rms_norm_eps=1e-5,
                 rope_theta=10000.0, tie_word_embeddings=False, max_position_embeddings=512),
}
mx.random.seed(0)
for name, cfg in CONFIGS.items():
    Model, Args = _get_classes(cfg)
    model = Model(Args.from_dict(cfg))
    w = {k: v.astype(mx.float32) for k, v in tree_flatten(model.parameters())}
    # make the embeddings / norms non-trivial
    w = {k: (v + 0.1 * mx.random.normal(v.shape) if "norm" in k else v) for k, v in w.items()}
    d = out / name / "orig"
    d.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(d / "model.safetensors"), w)
    (d / "config.json").write_text(json.dumps(cfg))
    print(name, len(w), "tensors")
