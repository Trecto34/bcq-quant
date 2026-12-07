export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
timeout 14400 .venv/bin/python code/bcq_quant.py polish --alloc alloc500k --bs 2 --rows 32 --seq 512 --bs-train 4 --epochs 1 --lr 3e-3 >> logs/p5_polish_500k.log 2>&1
echo PIPELINE_DONE rc=$? >> logs/p5_polish_500k.log
