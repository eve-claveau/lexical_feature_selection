Run filter
 · SH
#!/bin/bash
#SBATCH --account=def-yacineb
#SBATCH --time=8:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=app_log.txt
 
# Usage: sbatch run_filter.sh <path_to_filter.csv> <path_to_large_input.csv> [output.csv]
 
if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch run_filter.sh <path_to_filter.csv> <path_to_large_input.csv> [output.csv]"
    exit 1
fi
 
FILTER_PATH="$1"
CSV_PATH="$2"
OUTPUT_ARG=()
if [ -n "$3" ]; then
    OUTPUT_ARG=(--output "$3")
fi
 
module load scipy-stack
echo "Running filter on $CSV_PATH using $FILTER_PATH"
python3 src/apply_filter.py "$FILTER_PATH" "$CSV_PATH" "${OUTPUT_ARG[@]}"