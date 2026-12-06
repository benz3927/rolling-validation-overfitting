# Slides

- `Team3_Zhao_video_slides.pptx` / `.pdf`: 20-minute video deck (10 slides; the AI slide is last).
- `Team03_Slides.pptx` / `.pdf`: two-slide, three-minute class talk (the PDF is the file submitted for Dec 8).
- `speaking_notes.txt`: rehearsal notes.

## Where each picture comes from

Run every command from the repository root.

| Picture on the slides | File | Made by |
|---|---|---|
| Underfit, overfit and the hard case (video slide 2, talk slide 1) | `figures/overfitting_intro.png` | `python3 plot_overfitting_intro.py` |
| How rolling validation uses the data (video slide 3) | `figures/rolling_scheme.png` | `python3 plot_rolling_scheme.py` |
| True curve, data, and four fitted models (video slide 5) | `figures/experiment_setup.png` | `python3 plot_experiment_setup.py` |
| Selection graph with plain labels (video slide 6, talk slide 2) | `slides/talk_plot.png` | `python3 slides/plot_talk_figure.py` (reads `summary.json`) |
| Signal against noise (video slide 7) | `slides/signal_vs_fluctuation.png` | `python3 plot_results.py results.json` writes `figures/signal_vs_fluctuation.png`; then `cp figures/signal_vs_fluctuation.png slides/` |
| Formulas | `slides/formulas/*.png` | `python3 slides/make_formulas.py` (from the `.tex` files beside them) |

The two illustration pictures (slides 2 and 5) use one fixed sample of 1,000 points (seed 4).
The plotted curves illustrate one sample. On slide 5, the error labels are exact expected integrated squared errors over repeated training samples, not errors of the individual fitted curves shown. They exclude observation-noise variance; predicting a fresh noisy response adds the same variance of 1 to each candidate.

The decks themselves are edited in PowerPoint, using the Rutgers template.
