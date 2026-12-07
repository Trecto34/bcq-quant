export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
P=".venv/bin/python code/bcq_quant.py"
timeout 10800 $P gptq --alloc allocshort --bs 2 >> logs/p4_gptq_short.log 2>&1
echo PIPELINE_DONE rc=$? >> logs/p4_gptq_short.log
timeout 25200 $P polish --alloc alloc500k --tag distill --bs 2 --rows 64 --seq 512 --bs-train 4 --epochs 3 --lr 1e-3 >> logs/p5_distill_500k.log 2>&1
echo PIPELINE_DONE rc=$? >> logs/p5_distill_500k.log
