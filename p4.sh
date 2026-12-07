export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
timeout 18000 .venv/bin/python code/bcq_quant.py gptq --alloc alloc500k --bs 2 >> logs/p4_gptq_500k.log 2>&1
echo PIPELINE_DONE rc=$? >> logs/p4_gptq_500k.log
