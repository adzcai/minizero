#!/bin/bash

files=("ppo_rnn.py" "muzero_online.py" "alphazero_online.py" "alphazero_unplugged.py" "muzero_unplugged.py")

for file in "${files[@]}"; do
    echo "Running $file without arguments..."
    python "$file"
    
    echo "Running $file on MiniGrid-Maze-7x7 without preplay..."
    python "$file" --env_id MiniGrid-Maze-7x7 \
        --goal_emb_dim 16 \
        --total_timesteps 1_000_000

    echo "Running $file on MiniGrid-Maze-7x7 with preplay..."
    python "$file" --env_id MiniGrid-Maze-7x7 \
        --num_preplay 16 \
        --goal_emb_dim 16 \
        --total_timesteps 1_000_000
done
