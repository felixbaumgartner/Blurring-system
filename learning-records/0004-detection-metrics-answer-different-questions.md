# Detection Metrics Answer Different Questions

For the blurring system, evaluation is not one score.

The durable distinction is:

- IoU asks whether a predicted box overlaps the true object enough to count.
- Precision asks how many predicted blur boxes were truly private objects.
- Recall asks how many real private objects were found.
- A precision-recall curve shows the threshold tradeoff, not just one operating point.
- mAP summarizes ranked detection quality across thresholds, but it does not replace slice recall.
- Plain image accuracy is not enough because the product needs the exact pixels to blur.

Future lessons should keep using this interview shape:

```text
Name the product risk.
Choose the metric that exposes that risk.
Explain what action the metric should trigger.
```
