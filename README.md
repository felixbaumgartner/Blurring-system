# Street View Blur Lab

Street View Blur Lab is an interactive learning prototype for understanding how a privacy blurring system can be framed, built, evaluated, and improved as an object-detection problem.

The app simulates the full ML lifecycle for a street-scene privacy product: labeled data, detector outputs, confidence thresholding, non-max suppression, blur rendering, precision/recall evaluation, hard-slice error analysis, production reports, and retraining loops. It is intentionally a teaching prototype rather than a production detector; the goal is to make the ML concepts behind the blurring system explainable, testable, and memorable for interviews and future projects.

## Run It

```bash
npm install
npm run dev -- --port 5173
```

Open `http://127.0.0.1:5173/`.

## What Was Built

- A canvas street scene with faces and license plates.
- Simulated one-stage and two-stage detector outputs.
- Confidence thresholding.
- Non-max suppression (NMS) using IoU.
- Gaussian, pixelated, and solid-block privacy filters.
- Precision, recall, true positive, false positive, and false negative metrics.
- A user-report loop that adds missed privacy boxes.
- Learning panels that map the app back to requirements, ML objective, input/output, ML category choice, region proposal networks, classifier/refiner stages, one-stage networks, data preparation, model development, model selection, training/evaluation, and final blur.
- Guided demos that set the detector mode, pipeline stage, thresholds, ground-truth overlay, and report corrections for each concept.
- A hands-on practice lab with decision questions and simulator checks so concepts are learned by choosing, tuning, and verifying, not only reading.
- A project workflow board that turns the full ML lifecycle into interview-style missions: choose the ML category, inspect data preparation risk, assemble the model-development chain, make model-selection tradeoffs, and evaluate privacy failures.
- A data preparation lab for annotation QA, including good labels, missing labels, loose boxes, wrong classes, and COCO/Pascal/YOLO coordinate formats.
- A model development lab where you assemble one-stage and two-stage detector architectures from reusable blocks.
- A model selection lab where you choose one-stage or two-stage detectors under latency, recall, cost, and hard-slice constraints.
- A training signal lab where you diagnose whether bad examples corrupt class loss, box regression, background/objectness, or evaluation split integrity.
- A training loop lab where you read train/validation curves and choose between continuing training, improving generalization, early stopping, or hard-slice data collection.
- An evaluation metrics lab where you practice IoU gates, confidence operating points, precision-recall curves, and mAP versus plain accuracy.
- A training and evaluation lab where you choose thresholds, predict precision/recall, inspect false positives/false negatives, and connect misses back to privacy risk.
- A feedback loop lab where you turn false negatives, false positives, slice regressions, and user reports into the next data, training, release, and monitoring loop.
- A capstone lab where you practice the full interview and GitHub portfolio story: problem framing, architecture, evaluation defense, and project evidence.
- A recall drill that turns the lifecycle into interview-style prompts with answer scaffolds, feedback, memory cues, and simulator views.
- A two-year mastery loop with blank-page recall notes, transfer prompts, mastery checklists, self-ratings, spaced-review plans, and local progress persistence.

## Learning Spine

This project is still the blurring system. The learning structure exists to make the ML concepts second nature while building a concrete product.

```text
privacy requirement
-> choose ML category
-> prepare labeled data
-> develop detector model
-> select model family
-> train and evaluate
-> blur output
-> collect reports and retrain
```

## Project Workflow Missions

The app now treats the blurring system as a hands-on ML lifecycle case study:

```text
Category mission
-> defend object detection from the output shape

Data mission
-> catch label quality and slice-coverage failures

Model-development mission
-> connect convolutional features, detector heads, thresholds, and NMS

Model-selection mission
-> choose between one-stage and two-stage models using product constraints

Training-signal mission
-> diagnose what each labeled example teaches the detector

Training-loop mission
-> read train/validation curves and choose the next training action

Evaluation-metrics mission
-> choose the metric that exposes the product risk

Evaluation mission
-> explain precision, recall, false negatives, and slice analysis under privacy risk

Feedback-loop mission
-> convert failures into data, retraining, release gates, and monitoring

Capstone mission
-> explain the full project as an interview answer and portfolio artifact

Recall drill
-> retrieve the idea from memory
-> choose the strongest interview claim
-> connect it to the simulator evidence

Two-year mastery loop
-> pick one concept
-> write the interview answer from memory
-> check the three must-say points
-> prove transfer in another domain
-> rate recall honestly and schedule review
```

Each mission includes a decision prompt, immediate feedback, a memory cue, and a button that loads a matching simulator state.

The recall drill is the retention layer. It focuses on the explanations you should be able to give without notes: why detection is the right category, why missing labels hurt recall, what convolutional features do, why an RPN exists, how model selection follows product risk, and why evaluation needs slice analysis.

The two-year mastery loop is stricter and more explicit. Its purpose is to turn one concept into a reusable explanation. A concept only counts as ready when you can write the answer from memory, include every must-say point, transfer the idea outside the blurring system, and mark the recall as solid. Progress is stored in the browser so the app can become a recurring review tool instead of a one-session demo.

Each learning topic has a guided demo. Clicking a topic in the left panel, a learning-spine card, or the demo button changes the app state so the canvas shows the concept being discussed. For example:

```text
RPN topic
-> lower confidence threshold
-> show many candidate proposals
-> observe duplicate and loose boxes

Training/evaluation topic
-> switch to one-stage mode
-> raise confidence threshold
-> compare predictions against ground truth
-> reason about false negatives

Blur topic
-> move to final blur output
-> add a report correction
-> see how production feedback protects missed regions
```

Each topic also has a practice lab. Some prompts ask you to choose the right interview answer. Others ask you to manipulate the detector controls and then check your setup:

```text
RPN practice
-> start from a normal threshold
-> lower confidence until broad proposals appear
-> check that candidate count and threshold match the goal

Training/evaluation practice
-> start with strict one-stage filtering
-> lower the threshold until false negatives reach zero
-> notice the precision/recall tradeoff

Blur practice
-> start from a missed-object case
-> add a user report correction
-> verify that the blur output includes the report
```

### 1. Choosing the ML category

The blurring system needs to know both:

```text
what object is private?
where is it in the image?
```

That makes object detection the right category. Plain classification could say "this image contains a face", but it would not tell the renderer where to blur.

### 2. Data preparation

A detector needs images with bounding-box labels:

```text
face:          x, y, width, height
license plate: x, y, width, height
```

Important dataset work includes collection, annotation, train/validation/test splitting, augmentation, class balance, label QA, and edge-case coverage.

The hands-on data preparation lab makes this concrete:

```text
inspect an annotation
-> decide whether it is clean, missing, loose, or wrong-class
-> see the same box as COCO, Pascal VOC, and YOLO coordinates
-> connect the label issue to recall, IoU, class confusion, or false negatives
```

### 3. Model development

The model can be understood as:

```text
image
-> convolutional backbone
-> feature maps
-> detection head
-> class scores + box offsets
-> thresholding + NMS
```

Convolutional layers learn spatial visual patterns. Early layers learn edges and textures. Deeper layers combine those patterns into features for faces, plates, vehicles, signs, and scene context.

The hands-on model development lab makes the architecture concrete:

```text
two-stage:
pixels -> convolutional backbone -> feature maps -> RPN -> classifier/refiner -> threshold -> NMS -> blur

one-stage:
pixels -> convolutional backbone -> feature maps -> dense detector head -> threshold -> NMS -> blur
```

The exercise is meant to make the interview story automatic: convolutions create spatial features, detector heads predict classes and box offsets, and post-processing turns many raw boxes into the final blur-ready set.

### 4. Region Proposal Network

In a two-stage detector:

```text
image -> backbone feature maps -> RPN -> candidate regions
```

The RPN asks "where might an object be?" It scores anchors as object-like or background and adjusts their coordinates toward likely object boundaries.

### 5. Classifier and refiner stage

The second stage asks:

```text
what is inside this proposal?
how should the box be adjusted?
```

For this project, the classifier/refiner decides whether a proposal is a face, license plate, or background, then tightens the box before NMS.

### 6. One-stage networks

One-stage detectors skip the separate proposal stage:

```text
image -> feature maps -> dense grid/anchors -> boxes + classes
```

They are usually faster and simpler to deploy, but small objects can be harder if the grid or anchor setup is coarse.

### 7. Model selection

Model selection is a product decision:

```text
two-stage: often stronger small-object recall, usually slower
one-stage: faster throughput, often simpler deployment
```

For privacy blurring, recall is especially important because a false negative can expose a face or plate.

The hands-on model selection lab makes the tradeoff concrete:

```text
scenario
-> inspect product constraints
-> compare one-stage vs two-stage on recall, latency, cost, and slice risk
-> choose the detector family
-> load the matching simulator view
```

The interview habit to build is: name the product constraint first, then justify the model. For example, offline privacy processing may justify a slower two-stage detector for recall, while live previews or edge-device filters may require a faster one-stage model.

### 8. Training signal

Training combines classification and localization:

```text
loss = classification loss + box regression loss
```

The hands-on training signal lab makes this concrete:

```text
inspect one bad example
-> decide whether it corrupts the class label, box coordinates, background/objectness signal, or split integrity
-> connect the bad signal to the blurring product risk
-> name the repair before training or trusting evaluation
```

The durable interview answer is: labels are not paperwork; they are the target the model is rewarded for matching. A wrong class teaches the wrong semantic output, a loose box teaches poor localization, a missing box can teach background, and a leaky split makes evaluation look safer than reality.

### 9. Training loop

The training loop is the repeated process that turns labels into detector behavior:

```text
batch -> forward pass -> loss -> backprop -> update -> validation
```

The hands-on training loop lab makes this concrete:

```text
read a small training curve
-> identify underfitting, overfitting, early-stopping, or hard-slice failure
-> choose the next training action
-> connect the action to privacy risk in the blurring system
```

The durable interview answer is: do not say "train more" by reflex. If train and validation loss are both high, debug learning or continue training. If train improves while validation worsens, handle overfitting. If validation was best earlier, select that checkpoint. If the average metric hides tiny-face failures, create a hard-slice training and evaluation loop.

### 10. Evaluation metrics

Evaluation metrics answer different questions:

```text
IoU: did the predicted box overlap the real object enough?
precision: how many predicted blur boxes were actually private?
recall: how many real private objects were found?
mAP: how well does the detector rank boxes across thresholds?
```

The hands-on evaluation metrics lab makes this concrete:

```text
read the metric evidence
-> choose the metric interpretation
-> connect the metric to privacy risk
-> load the simulator state that shows the same failure mode
```

The durable interview answer is: do not report plain accuracy for a detector. The blurring system needs boxes, classes, confidence scores, and localization quality. Use IoU to decide matches, precision/recall to understand an operating point, PR curves and mAP to compare ranking quality, and slice recall to catch privacy failures hidden by averages.

### 11. Training and evaluation

Evaluation should include precision, recall, IoU, mAP, latency, and slice analysis for hard cases such as tiny faces, angled plates, night scenes, occlusion, unusual geography, and poor image quality.

The hands-on training/evaluation lab turns this into a threshold decision:

```text
scenario
-> choose strict, balanced, or recall-first thresholding
-> compare precision, recall, TP, FP, and FN
-> inspect which private objects were missed
-> load the matching simulator view
```

The memory anchor is:

```text
threshold up   -> fewer predictions -> often higher precision, lower recall
threshold down -> more predictions  -> often higher recall, lower precision
```

For this blurring system, the interview answer is not just "maximize accuracy." You explain the product risk first: a false negative may expose a face or plate, while a false positive usually only blurs harmless pixels. That is why recall, slice analysis, and hard-case evaluation matter so much.

### 12. Error analysis and production feedback

Evaluation only matters if it changes the next loop.

The feedback loop is:

```text
production signal
-> reproduce the failure
-> convert it into labeled evidence
-> add it to a named training/evaluation slice
-> retrain, tune, or calibrate
-> gate release on the slice metric
-> monitor whether similar failures decrease
```

The hands-on feedback loop lab makes this concrete:

```text
read the failure evidence
-> choose the next ML action
-> distinguish quick threshold patches from real data loops
-> load the simulator state that shows the failure or report correction
```

The durable interview answer is: do not stop at "the model missed something." Name the failure type, turn the example into a labeled hard slice, decide whether the fix is data, threshold, model, or release gating, and prove the next model improved the slice before shipping.

### 13. Capstone explanation

The final skill is compressing the full project into a clear explanation.

The capstone answer is:

```text
product goal
-> required ML output
-> model pipeline
-> training and data decisions
-> evaluation and failure analysis
-> production feedback loop
-> portfolio evidence
```

The hands-on capstone lab makes this concrete:

```text
interview prompt
-> choose the strongest explanation
-> read the answer shape
-> connect it to the simulator view
-> name the GitHub artifact that should prove the learning
```

The durable interview answer is: this is a privacy blurring system, so the model must locate faces and plates, not merely classify images. The project demonstrates object detection framing, labeled bounding-box data, one-stage/two-stage tradeoffs, training and evaluation logic, precision/recall/mAP/slice analysis, and a production feedback loop. The GitHub repo should make those decisions visible through the demo, README, learning records, limitations, and next experiments.

## Core Intuitions

### 1. Privacy goal vs ML goal

The product goal is: protect user privacy by hiding faces and license plates before an image is shown.

The ML model cannot optimize "privacy" directly. We turn it into a measurable objective:

```text
image -> set of boxes + class labels + confidence scores
```

If those boxes are accurate, the renderer can blur the right pixels.

### 2. Object detection is two tasks at once

Each prediction has:

```text
box = (x, y, width, height)
class = face | license plate
score = model confidence
```

Box prediction is regression because coordinates are continuous numbers. Class prediction is classification because the label comes from a fixed set.

### 3. IoU tells us whether a predicted box is good

Intersection over Union compares a prediction to ground truth:

```text
IoU = area(prediction intersection truth) / area(prediction union truth)
```

An IoU of 1.0 means perfect overlap. An IoU near 0 means the boxes barely overlap. Detection systems often count a prediction as correct only if IoU is at least 0.5 or another chosen threshold.

### 4. NMS removes duplicate boxes

Detectors often output several boxes around the same object. NMS works like this:

```text
1. Sort boxes by confidence score.
2. Keep the highest-scoring box.
3. Remove lower-scoring boxes with IoU above the NMS threshold.
4. Repeat.
```

Low NMS threshold removes more overlaps. High NMS threshold keeps more neighboring boxes.

### 5. Precision and recall expose the privacy tradeoff

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
```

For a privacy system, recall is especially important: a false negative means a face or plate was missed. A false positive may blur harmless pixels, which is annoying but usually less risky.

### 6. Two-stage vs one-stage detectors

Two-stage detector:

```text
image -> region proposals -> classifier/refiner -> boxes
```

This is usually slower but can be strong for small or difficult objects.

One-stage detector:

```text
image -> dense grid/anchors -> boxes and classes
```

This is usually faster and simpler to deploy at large scale.

### 7. Blurring is downstream of detection

The blur algorithm only receives boxes. It does not know what a face or plate is. Padding helps cover detector error:

```text
blurred box = detected box expanded by padding
```

If the detector misses the object, the blur step has nothing useful to blur. That is why feedback, evaluation, and retraining matter.

## Important Caveat

This is an educational simulator, not a production detector. A real system would use trained face and license plate models, large annotated datasets, fairness audits, reporting workflows, and human review for edge cases.
