# Phase 7 ? Deep Learning and Sequence Modeling

## 1. Executive Summary

Phase 7 implemented and evaluated a feed-forward neural network using
60-session windows and 26 features per observation.

A five-seed experiment, ensemble, and empirical prediction interval
were completed.

TensorFlow, Keras, PyTorch, and JAX were unavailable in the existing
environment. No additional packages were installed.

**Phase status: PARTIALLY COMPLETE.**

## 2. Dataset and Experimental Design

- Training sequences: 22,788
- Validation sequences: 4,320
- Test sequences: 4,332
- Sequence length: 60 sessions
- Features per session: 26
- Input representation: 60 x 26
- Split: Existing 70/15/15 prepared dataset
- Target: Next-session adjusted log return
- Evaluation: Held-out test observations

## 3. Feed-Forward MLP

Architecture: 1560 input values, hidden layers (32, 16), ReLU activation.

Training configuration:
- Optimizer: Adam
- Maximum epochs: 40
- Early stopping patience: 12
- Best checkpoint selected using validation MAE
- shuffle=False

Implementation: scikit-learn MLPRegressor.

Huber loss and dropout were not implemented.

## 4. Multi-Seed Experiment

Seeds: 11, 21, 42, 84, 126.

 seed  best_epoch  best_validation_mae  test_mae  test_rmse   test_r2  directional_accuracy_percent
   11           2             0.016412  0.017582   0.024311 -0.333838                     51.223453
   21           3             0.014503  0.015368   0.021781 -0.070675                     51.131117
   42           2             0.015387  0.016254   0.022796 -0.172747                     51.108033
   84           3             0.015228  0.016265   0.022784 -0.171510                     50.069252
  126           2             0.015684  0.016738   0.023187 -0.213393                     49.746076

## 5. Final Common Test Comparison

              Model  Observations      MAE     RMSE        R2  Directional_Accuracy_percent
       RandomForest          4332 0.014565 0.021032  0.001705                     52.146814
     FeedForwardMLP          4332 0.016254 0.022796 -0.172747                     51.108033
FiveSeedMLPEnsemble          4332 0.015080 0.021648 -0.057582                     50.461681
 ZeroReturnBaseline          4332 0.014568 0.021061 -0.001021                     47.760849

Random Forest achieved the lowest MAE and RMSE among evaluated models.
The five-seed ensemble improved upon the original MLP but did not surpass
Random Forest or the zero-return baseline.

Random Forest's advantage over the zero-return baseline is extremely small
and should not be overstated.

## 6. Five-Seed Ensemble

- MAE: 0.01507999
- RMSE: 0.02164753
- R-squared: -0.05758202
- Directional accuracy: 50.4617%
- Mean prediction standard deviation across seeds:
  0.00718727

## 7. Empirical Prediction Interval

- Nominal coverage: 90.0%
- Observed test coverage: 88.3657%
- Average interval width: 0.06140513
- Validation residual radius:
  0.03070256
- Calibration observations: 4320

The interval uses the validation absolute-residual quantile.
Observed test coverage does not guarantee future coverage.

## 8. Price-Space Evaluation

Adjusted prices were reconstructed using:

P_hat(t+1) = P(t) * exp(predicted log return)

The zero-return baseline predicts no change in adjusted price.
Results are stored in price_space_comparison.csv.

## 9. Incomplete Original Requirements

The following requirements remain incomplete:

1. LSTM architecture.
2. GRU architecture.
3. Bidirectional LSTM architecture.
4. Transformer encoder with positional encoding and multiple blocks.
5. Huber loss and dropout-based training.
6. Native Keras model exports.
7. Full eight-model deep-learning comparison.

These architectures were not represented as implemented because the
required frameworks were unavailable.

## 10. Saved Artifacts

- multiseed_results.csv
- multiseed_training_history.csv
- five_seed_ensemble_predictions.parquet
- five_seed_ensemble_summary.json
- final_common_test_comparison.csv
- ensemble_prediction_intervals.parquet
- ensemble_interval_summary.json
- price_space_comparison.csv
- price_space_predictions.parquet
- Individual MLP models under models/neural/

## 11. Final Conclusion

The feed-forward MLP and five-seed ensemble were evaluated on held-out
test observations alongside Random Forest and the zero-return baseline.

The ensemble reduced error relative to the original MLP, but Random Forest
remained the strongest evaluated model. Its performance was nearly
identical to the zero-return baseline.

Phase 7 produced sequence-modeling experiments, reproducible artifacts,
and empirical uncertainty estimates. However, the original deep-learning
architecture exit gate has not been satisfied.

**Final status: PARTIALLY COMPLETE.**


## 12. Final Verification and Training Diagnostics

### Common held-out test evaluation

All four compared models were evaluated on the same 4,332 observations,
covering 12 tickers from 2025-06-30 to 2026-12-03.

Maximum difference between actual returns across the aligned prediction
datasets: 0.0.

              Model  Observations      MAE     RMSE        R2  MAPE_percent_excluding_near_zero  Directional_accuracy_percent
       RandomForest          4332 0.014565 0.021032  0.001705                        113.354474                     52.146814
     FeedForwardMLP          4332 0.016254 0.022796 -0.172747                        303.327899                     51.084949
FiveSeedMLPEnsemble          4332 0.015080 0.021648 -0.057582                        190.399031                     50.461681
 ZeroReturnBaseline          4332 0.014568 0.021061 -0.001021                        100.000000                           NaN

The Random Forest achieved the lowest MAE and RMSE. Its advantage over
the zero-return baseline is extremely small.

The MLP and five-seed ensemble did not outperform the baseline.

MAPE is included for completeness but is not a reliable primary metric
for daily returns because actual returns can be close to zero. Directional
accuracy for the zero-return baseline is N/A because it makes no directional
forecast.

### Training diagnostics

- Best validation epoch: 2
- Best validation MAE: 0.01538693
- Training MAE at best epoch: 0.01335962
- Final training MAE: 0.01116496
- Final validation MAE: 0.01669249
- Validation deterioration from best: 0.00130556

The training MAE continued decreasing while validation MAE deteriorated
after the second epoch. This is evidence of overfitting. Early stopping
selected the best validation checkpoint.

### Multi-seed stability

Across five seeds:

- Mean test MAE: 0.01644141
- Standard deviation of test MAE: 0.00080738
- Mean test RMSE: 0.02297179
- Standard deviation of test RMSE: 0.00091160
- Mean test R-squared: -0.19243269
- Mean directional accuracy: 50.6556%

### Final Phase 7 exit assessment

Completed:
- Sequence-window dataset preparation and split reuse.
- Feed-forward MLP training with Adam.
- Manual validation-based early stopping and best checkpoint restoration.
- Five independent random seeds.
- Five-seed prediction ensemble.
- Common held-out test comparison.
- Five evaluation metrics, with limitations documented.
- Adjusted-price evaluation.
- Empirical validation-residual prediction interval.
- Training diagnostics and saved experiment artifacts.

Not completed:
- LSTM.
- GRU.
- Bidirectional LSTM.
- Transformer encoder.
- Huber-loss and dropout-based deep-learning training.
- Native Keras model exports.
- Full eight-model deep-learning comparison.

TensorFlow, Keras, PyTorch and JAX were unavailable in the existing
environment. These architectures have not been implemented or claimed
as completed.

**Final Phase 7 status: PARTIALLY COMPLETE ? available-environment
experiments and evaluation completed; framework-dependent architectures
remain outstanding.**
