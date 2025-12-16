#!/bin/bash

files=("ppo_rnn.py" "muzero_online.py" "alphazero_online.py" "alphazero_unplugged.py" "muzero_unplugged.py")

for run in {1..3}; do
    echo "Starting run $run..."
    for file in "${files[@]}"; do
        echo "Running $file on Empty-6x6..."
        python "$file" \
            --group v0-bench

        echo "Running $file on EmptyRandom-5x5..."
        python "$file" --env_id MiniGrid-EmptyRandom-5x5 \
            --group v0-bench

        echo "Running $file on EmptyRandom-16x16..."
        python "$file" --env_id MiniGrid-EmptyRandom-16x16 \
            --group v0-bench
        
        echo "Running $file on MiniGrid-Maze-7x7 without preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7 \
            --group v0-bench \
            --goal_emb_dim 16 \
            --total_timesteps 1_000_000

        echo "Running $file on MiniGrid-Maze-7x7 with preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7 \
            --group v0-bench \
            --num_preplay 16 \
            --goal_emb_dim 16 \
            --total_timesteps 1_000_000

        echo "Running $file on MiniGrid-Maze-7x7-rotation without preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7-rotation \
            --group v0-bench \
            --goal_emb_dim 16 \
            --total_timesteps 2_000_000

        echo "Running $file on MiniGrid-Maze-7x7-rotation with preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7-rotation \
            --group v0-bench \
            --num_preplay 16 \
            --goal_emb_dim 16 \
            --total_timesteps 2_000_000

        echo "Running $file on MiniGrid-Maze-7x7-rotation-opposite without preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7-rotation-opposite \
            --group v0-bench \
            --goal_emb_dim 16 \
            --total_timesteps 2_000_000

        echo "Running $file on MiniGrid-Maze-7x7-rotation-opposite with preplay..."
        python "$file" --env_id MiniGrid-Maze-7x7-rotation-opposite \
            --group v0-bench \
            --num_preplay 16 \
            --goal_emb_dim 16 \
            --total_timesteps 2_000_000
    done
done
