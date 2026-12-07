set -e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/bcq
P=".venv/bin/python code/bcq_quant.py"
timeout 7200 $P sense --bs 2 >> logs/p2_sense.log 2>&1
timeout 600 $P alloc --bpw 2.37 --name alloc500k > logs/p3_alloc.log 2>&1
timeout 600 $P alloc --bpw 2.79 --name allocshort >> logs/p3_alloc.log 2>&1
timeout 14400 $P gptq --alloc alloc500k --bs 2 > logs/p4_gptq_500k.log 2>&1
echo PIPELINE_DONE >> logs/p4_gptq_500k.log
