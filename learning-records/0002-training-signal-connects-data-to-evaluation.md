# Training Signal Connects Data To Evaluation

Bad labels are not just messy data. They become the signal the detector is rewarded for matching during training.

For the blurring system, the durable distinction is:

- A wrong class label corrupts the classification signal.
- A loose box corrupts the localization or box-regression signal.
- A missing privacy object can teach the detector that a real face or plate is background.
- A leaky split makes evaluation look safer than reality because the test set no longer proves transfer.

Future lessons should keep connecting examples back to this chain:

```text
annotation quality -> training signal -> detector behavior -> evaluation evidence -> privacy risk
```
