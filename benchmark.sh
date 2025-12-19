#!/bin/bash

files=("muzero_unplugged.py" "alphazero_unplugged.py" "muzero_online.py" "alphazero_online.py" "ppo_rnn.py")

# Non-maze envs
env_args=(
    "--env_id MiniGrid-Empty-5x5"
    "--env_id MiniGrid-EmptyRandom-5x5"
    "--env_id MiniGrid-EmptyRandom-16x16"
)

# Generate maze envs for multiple sizes
maze_sizes=("7x7" "18x23")
maze_suffixes=("" "-rotation" "-rotation-opposite")

for size in "${maze_sizes[@]}"; do
    for suffix in "${maze_suffixes[@]}"; do
        env_id="MiniGrid-Maze-${size}${suffix}"

        if [[ "$size" == "18x23" ]]; then
            total_ts="4_000_000"
        elif [[ -z "$suffix" ]]; then
            total_ts="1_000_000"
        else
            total_ts="2_000_000"
        fi

        # Without preplay
        env_args+=( "--env_id ${env_id} --num_envs 512 --goal_emb_dim 16 --total_timesteps ${total_ts}" )
        # With preplay
        env_args+=( "--env_id ${env_id} --num_envs 512 --num_preplay 16 --goal_emb_dim 16 --total_timesteps ${total_ts}" )
    done
done

for run in {1..3}; do
    echo "Starting run $run..."
    for file in "${files[@]}"; do
        for args in "${env_args[@]}"; do
            echo "Running $file with args: ${args:-<default-env>}"
            python "$file" $args --group v2-bench
        done
    done
done
