set -x
source ~/bcq/.venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install "git+https://github.com/huggingface/transformers" accelerate pyarrow
python -c "import torch,transformers;print(torch.__version__,torch.version.cuda,torch.cuda.is_available(),transformers.__version__)"
python -c "import transformers.models.qwen4_moe.modeling_qwen4_moe as m;print('qwen4_moe ok')"
