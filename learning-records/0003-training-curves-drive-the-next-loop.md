# Training Curves Drive The Next Loop

Training is not one command. It is a repeated loop:

```text
batch -> forward pass -> loss -> backprop -> update -> validation
```

The durable lesson for the blurring system is to read evidence before choosing the next action:

- Train loss high and validation loss high means the detector may be underfitting or not learning enough.
- Train loss falling while validation loss rises means the detector is overfitting training scenes.
- The best validation checkpoint can happen before the final epoch.
- Average validation quality can hide hard-slice privacy failures such as tiny distant faces.

Future lessons should keep asking:

```text
What does the curve say?
What product risk remains?
What should the next training loop change?
```
