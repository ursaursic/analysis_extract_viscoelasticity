
import pandas as pd
import os

import matplotlib.pyplot as plt
import seaborn as sns
import h5py
from tqdm import tqdm  # For displaying progress bars during iteration
import yaml  # For reading YAML configuration files
import argparse  # For parsing command-line arguments

from colors_TUD import *
from utils import *


def main(config_path):
    # Load configuration from YAML file
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    dir_plots = os.path.join(config['dir_parent'], '3_output')

    force_ranges = config['force_ranges']  # Force ranges for averaging curves
    subtract_backgroung = config['subtract_background']  # Whether to subtract background from displacement

    displacement_column = 'CORRECTED DISPLACEMENT [um]' if subtract_backgroung else 'DISPLACEMENT [um]'  # Use the original displacement, not corrected
    subtr_bck_label = 'subtr_bck' if subtract_backgroung else 'no_subtr_bck'

    df_all_tracks = pd.read_csv(dir_plots + f'/results/all_full_tracks_{subtr_bck_label}.csv')
    df_all_tracks.dropna(subset=[displacement_column], inplace=True)

    # load properties data
    df_results_all = pd.read_csv(dir_plots + f'/results/results_material_properties_{subtr_bck_label}.csv')
    df_results_all.sort_values(by=['TRACK_ID'], ascending=False, inplace=True)
    df_results_all.dropna(subset='condition', inplace=True)

    # df_results_filtered = filter_data_recovery(df_results_all)

    df_results_from_averaged_tracks = pd.DataFrame(columns=['filename', 'condition', 'NORMALIZED_TIME', displacement_column,'MAGNET_STATUS',  'AVG_FORCE', 'COUNT'])


    df_all_tracks['USABLE'] = 0
    for filename in df_all_tracks['filename'].unique(): # TODO change to full range
        print('Working on file:', filename)
        df_file = df_all_tracks[df_all_tracks['filename']==filename]

        for force_range in tqdm(force_ranges):
            
            df_force_range = df_file.loc[(df_file['AVG_FORCE']>=force_range[0])&(df_file['AVG_FORCE']<force_range[1]), ['filename', 'condition', 'LABEL', 'TRACK_ID', 'PULSE_NUMBER', 'NORMALIZED_TIME', displacement_column,'MAGNET_STATUS',  'AVG_FORCE']]
            df_grouped_mean = df_force_range.groupby(by=['NORMALIZED_TIME']).mean(numeric_only=True).reset_index()
            df_grouped_sem = df_force_range.groupby(by=['NORMALIZED_TIME']).sem(numeric_only=True).reset_index()
            df_grouped_std = df_force_range.groupby(by=['NORMALIZED_TIME']).std(numeric_only=True).reset_index()
            df_grouped_mean['COUNT'] = df_force_range.groupby(by=['NORMALIZED_TIME']).count()['LABEL'].values
            df_grouped_mean['FORCE_RANGE_LOW'] = force_range[0]
            df_grouped_mean['FORCE_RANGE_HIGH'] = force_range[1]
            df_grouped_mean['filename'] = filename
            df_grouped_mean['sem'] = df_grouped_sem[displacement_column]
            df_grouped_mean['std'] = df_grouped_std[displacement_column]

            if len(df_force_range) > 50:
                print('  Force range:', force_range)
                condition = df_force_range['condition'].values[0]
                df_grouped_mean['condition'] = condition

                fig = plt.figure(figsize=(4, 4), dpi=300)
                time_grouped = df_grouped_mean['NORMALIZED_TIME'].values

                if len(time_grouped) == 0:
                    continue
                displacement_grouped = df_grouped_mean[displacement_column].values

                displacement_grouped_sem = df_grouped_sem[displacement_column].values

                plt.plot(time_grouped, displacement_grouped, '.-', color=colors_TUD['dunkelblau'], label='Sample mean')

                plt.fill_between(time_grouped,
                displacement_grouped - displacement_grouped_sem, 
                displacement_grouped + displacement_grouped_sem,
                color=colors_TUD['dunkelblau'], alpha=0.2, label='SEM')

                try:
                    ##### fit ######
                    # t_1 = time_grouped[np.argmax(displacement_grouped[:12])]
                    t_1 = 5
                    x_fit = np.linspace(0, np.max(time_grouped), len(time_grouped))

                    # weights for a better fit
                    sigma = np.ones_like(displacement_grouped)
                    sigma[:4] = 0.3
                    sigma[7:12] = 0.3*np.ones(5)
                    
                    yfit, popt, pcov = get_fit_jeff_full(x_fit, time_grouped, displacement_grouped,
                                    np.average(df_grouped_mean.loc[(df_grouped_mean['MAGNET_STATUS']==1), 'AVG_FORCE'].values), t_1, sigma=sigma)
                    
                    df_grouped_mean['popt'] = len(df_grouped_mean)*[popt]
                    df_grouped_mean['pcov'] = len(df_grouped_mean)*[pcov]
                    
                    plt.plot(x_fit, yfit, '--', color=colors_TUD['grau100'], label=f'Jeffreys fit (k = {popt[0]:.2d} $\\pm$ {pcov[0][0]:.2d}, eta1 = {popt[1]:.2d} $\\pm$ {pcov[1][1]:.2d}, eta2 = {popt[2]:.2d} $\\pm$ {pcov[2][2]:.2d})')
                except: 
                    print('No fit possible')

                # plot all tracks 

                for track in df_force_range['TRACK_ID'].unique():
                    for pulse in df_force_range.loc[df_force_range['TRACK_ID']==track, 'PULSE_NUMBER'].unique():
                        df = df_force_range[(df_force_range['TRACK_ID']==track)&(df_force_range['PULSE_NUMBER']==pulse)]
                        df = df.sort_values(by='NORMALIZED_TIME', ascending=True)
                        plt.plot(df['NORMALIZED_TIME'], df[displacement_column], '-', color=colors_TUD['dunkelblau'], alpha=0.02)

                
                plt.xlabel('Time (s)')
                plt.ylabel('Displacement ($\\mathrm{\\mu}$m)')
                plt.title(f'Condition: {condition}, Force range {force_range} pN')
                plt.legend(loc='upper right')
                plt.ylim(0, 150)
                plt.xlim(0, 20)
                plt.tight_layout()
                plt.savefig(f'{dir_plots}/results/averaged_tracks/result_displacement_curve_averaged_all_{filename}_{force_range[0]}-{force_range[1]}pN_{subtr_bck_label}.svg', format='svg')


                df_results_from_averaged_tracks = pd.concat([df_results_from_averaged_tracks, df_grouped_mean], ignore_index=True)

    df_results_from_averaged_tracks.to_csv(f'{dir_plots}/results/averaged_tracks_per_force_range_all.csv', index=False)


if __name__ == '__main__':
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Process magnetic tweezers data and generate extended measurements.')
    parser.add_argument('config', type=str, help='Path to the configuration file')
    
    # Run the main function with the provided config file
    args = parser.parse_args()
    main(args.config)
    print('All done! :)')

