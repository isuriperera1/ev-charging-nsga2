# Visualisations (Kaggle cells used for the report's illustration figures)

These scripts are the Kaggle notebook cells that drew the simulator replays, the NSGA-II evolution plots and the one-page dashboards.
They expect the frozen code copied to `/kaggle/working/demo` (or `CW_ROOT` set to the code folder) and the UrbanEV data available as in the main README.
Run the three files of a folder in order, in one session: 1 → 2 → 3 (the dashboard reuses variables from 1 and 2).

| Folder / file | What it draws | Report figure |
|---|---|---|
| `quick_demo/1–3` | Reduced demonstration settings (540 extra ports in 23 zones) | Figure 4 |
| `full_settings/1–3` | Full settings: recommended plan, 737 ports in 34 zones; peak day 7 Jan 2023 at ×1.75 | Figures 5, 6 and 7 |
| `full_settings/4_dashboard_seed1_growth1.3.py` | Stand-alone second check: seed 1, growth ×1.3, 10 Jan 2023 | Figure 8 |

Outputs: `simulator_day.gif`, `simulator_peak_hour.png`, `nsga2_evolution.gif`, `nsga2_final_generation.png`, `dashboard.png`, `dashboard_3.png`.
The report figures are panels cropped from these dashboards. Single-day numbers are illustrations, not headline results.
