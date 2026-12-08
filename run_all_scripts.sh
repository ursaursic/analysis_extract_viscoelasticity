#!/bin/bash
cd /Users/ursic/PhD/Projects/analysis_extract_viscoelasticity
conda init
conda activate aster_rheology

# Run the first Python script with its argument
echo "Running 0_add_info_to_df.py with config.yml"
python 0_add_info_to_df.py config_extract.yml

# Run the second Python script with its argument
echo "Running 1_plot_trajectories.py with config.yml"
python 1_plot_trajectories.py config_extract.yml

# Run the third Python script with its argument
echo "Running 2_analyze_material_properties.py with config.yml"
python 2_analyze_material_properties.py config_extract.yml

# Run the third Python script with its argument
echo "Running 3_average_curves.py with config.yml"
python 3_average_curves.py config_extract.yml