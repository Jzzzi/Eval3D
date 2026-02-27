#! /bin/bash

# Activate conda environment
source /mnt/bn/embodied-yg2/liujinkun/miniforge3/bin/activate /mnt/bn/embodied-yg2/liujinkun/envs/eval3d/

# Change to the project root directory
cd "$(dirname "$(dirname "$0")")"

# Run the main program

python main.py --config configs/eval_vggt.yaml
