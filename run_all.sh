#!/bin/sh
# Runs every experiment in order (a few hours on 4 cores). Script 00_asl_counts.py reads the letters directly from Hugging Face.
set -e
cd "$(dirname "$0")"
sh 00_download_recordings.sh
python3 00_asl_counts.py
python3 01_event_counts.py
python3 02_rate_attack.py
python3 03_cost_of_hiding.py
python3 04_rate_attack_letters.py
python3 05_exact_recovery.py
python3 06_content_attack.py
python3 07_rate_old_methods.py
python3 08_statistics.py
python3 09_speed_and_size.py
python3 10_drone_steps.py
python3 11_figures.py
python3 12_tables.py
