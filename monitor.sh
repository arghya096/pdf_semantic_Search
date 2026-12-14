#!/bin/bash

OUTPUT="docker_stats_$(date +%Y%m%d_%H%M%S).csv"

echo "timestamp,container,cpu_percent,memory_usage,memory_percent,net_io,block_io,pids" > "$OUTPUT"

echo "Recording Docker stats in $OUTPUT"
echo "Press Ctrl+C to stop."

while true; do
    TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

    docker stats --no-stream --format \
      "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}},{{.NetIO}},{{.BlockIO}},{{.PIDs}}" |
    while IFS= read -r LINE; do
        echo "$TIMESTAMP,$LINE" >> "$OUTPUT"
    done

    sleep 5
done
