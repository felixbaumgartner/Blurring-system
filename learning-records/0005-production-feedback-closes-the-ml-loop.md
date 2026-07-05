# Production Feedback Closes The ML Loop

Evaluation is useful only when it changes what the team does next.

For the blurring system, the durable distinction is:

- A false negative should become a named hard slice, not a vague complaint.
- A false positive may need hard negative examples, not only a higher threshold.
- A better average metric can still be unsafe if a critical privacy slice regresses.
- User reports become ML signal only after triage, verification, labeling, and slice evaluation.
- A release should be gated on privacy-critical slices, not only overall mAP.
- Monitoring should prove that similar production failures decrease after the fix.

Future lessons should keep using this loop:

```text
failure evidence -> labeled slice -> model or threshold change -> release gate -> production monitoring
```
