# Neural Network Learning Lab (R Shiny)

Interactive dashboard that trains a 3-5-4-2 neural network (written from scratch in base R) on `sensor_dataset.csv`.

## Files
- `app.R` - complete Shiny dashboard (Panels A-F) including the neural network code
  (initialisation, forward propagation, binary cross-entropy, back-propagation, mini-batch SGD)
- `sensor_dataset.csv` - supplied data (must be in the same folder as `app.R`)

## Setup
Install R and RStudio, then run once in the R console:
```r
install.packages(c("shiny", "plotly", "DT"))
```

## Run
1. Open `app.R` in RStudio.
2. Click **Run App** (or run `shiny::runApp()` in the console with the working directory set to this folder).
3. Use "Open in Browser" for a larger view.

## Dashboard panels
- **A. Data:** CSV preview and dimensions, feature distributions, target frequencies (including both alerts = 1), 70/15/15 split (126/27/27), standardisation statistics.
- **B. Network:** interactive 3-5-4-2 diagram, sample selection, per-neuron calculation (inputs x weights + bias -> z -> activation), weight matrix shapes (3x5, 5x4, 4x2).
- **C. Training controls (sidebar):** learning rate, epochs, hidden activation (ReLU / sigmoid), seed, batch size, threshold, Train / Reset, fresh-start vs continue training.
- **D. Learning curves:** training and validation binary cross-entropy per epoch, metrics, automatic interpretation, accuracy and gradient-norm plots.
- **E. Predictions:** three input sliders, two probabilities and alert decisions, test-set summary (evaluated only when the button is pressed).
- **F. Experiments:** learning rate (0.001 / 0.01 / 0.1), activation (ReLU vs sigmoid), epochs (20 / 100 / 300) with comparison table and curves.

## Design summary
- Inputs: temperature_c, vibration_mm_s, pressure_kpa (machine_id excluded). Outputs: overheat_alert, fault_alert.
- Split: 70/15/15 with fixed seed 42. Standardisation uses training-set mean and sd only (no leakage).
- Network: 3-5-4-2; hidden ReLU or sigmoid; two sigmoid outputs; binary cross-entropy averaged over both outputs and all observations.
- Optimiser: mini-batch SGD (default batch size 16, no momentum). Glorot-normal initialisation; the same seed gives the same initial weights.
- Training history (loss, accuracy, gradient norm) is recorded epoch by epoch from the real training run.

## Notes
- Data are synthetic and must not be used for real safety decisions.
- Packages used: R, shiny, plotly, DT. AI assistance (Claude) was used in developing the application; cite according to your course policy.