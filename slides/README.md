# Slides

- `rolling_validation_slides_RU.pptx` / `.pdf`: 20-minute video deck (10 slides).
- `Team3_3min_talk_RU.pptx` / `.pdf`: two-slide class talk.
- `speaking_notes.txt`: rehearsal notes.

## Where each picture comes from

Run every command from the repository root.

| Picture on the slides | File | Made by |
|---|---|---|
| Underfit, overfit and the hard case (video slide 2) | `figures/overfitting_intro.png` | `python3 plot_overfitting_intro.py` |
| True curve, data and fits (video slide 5) | `figures/true_curve_and_fits.png` | `python3 plot_true_curve.py` |
| Selection graph with plain labels (video slide 6, talk slide 2) | `slides/talk_plot.png` | `python3 slides/plot_talk_figure.py` (reads `summary.json`) |
| Signal against noise (video slide 7) | `slides/signal_vs_fluctuation.png` | `python3 plot_results.py results.json` writes `figures/signal_vs_fluctuation.png`; then `cp figures/signal_vs_fluctuation.png slides/` |
| Formulas | `slides/formulas/*.png` | `python3 slides/make_formulas.py` (from the `.tex` files beside them) |

The two illustration pictures (slides 2 and 5) use one fixed sample of 1,000 points (seed 4).
They show the setup. They are not results.

The decks themselves are edited in PowerPoint, using the Rutgers template.
