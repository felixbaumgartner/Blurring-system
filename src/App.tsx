import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Database,
  Eye,
  EyeOff,
  Gauge,
  GitBranch,
  Layers,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Target,
  Zap,
} from "lucide-react";
import { ComponentType, useEffect, useMemo, useState } from "react";
import { SceneCanvas } from "./SceneCanvas";
import {
  BlurMethod,
  CANVAS_HEIGHT,
  CANVAS_WIDTH,
  Detection,
  DetectorMode,
  PipelineStep,
  type Box,
  candidateDetections,
  classLabels,
  nearestTruthIou,
  nonMaxSuppression,
  reportCorrections,
  scoreDetections,
  truthObjects,
} from "./model";

type IconComponent = ComponentType<{ size?: number; strokeWidth?: number }>;
type DemoSettings = {
  step: PipelineStep;
  mode: DetectorMode;
  confidenceThreshold: number;
  iouThreshold: number;
  blurMethod?: BlurMethod;
  showTruth?: boolean;
  reportedIds?: string[];
};

type PracticeCheckId = "rpn-proposals" | "one-stage-miss" | "recover-recall" | "report-loop";

type ChoicePractice = {
  kind: "choice";
  title: string;
  prompt: string;
  memoryCue: string;
  choices: Array<{
    id: string;
    label: string;
    correct: boolean;
    feedback: string;
  }>;
};

type SimulatorPractice = {
  kind: "simulator";
  title: string;
  prompt: string;
  goal: string;
  memoryCue: string;
  startLabel: string;
  startSettings: DemoSettings;
  checkId: PracticeCheckId;
  success: string;
  hint: string;
};

type PracticeChallenge = ChoicePractice | SimulatorPractice;

type PracticeResponse = {
  choiceId?: string;
  started?: boolean;
  checked?: boolean;
  passed?: boolean;
};

type PracticeSnapshot = {
  step: PipelineStep;
  mode: DetectorMode;
  confidenceThreshold: number;
  visibleCandidates: Detection[];
  finalDetections: Detection[];
  metrics: ReturnType<typeof scoreDetections>;
  showTruth: boolean;
  reportedIds: string[];
};

type LifecycleStageId = "category" | "data" | "development" | "selection" | "evaluation";

type LifecycleMission = {
  id: LifecycleStageId;
  label: string;
  concept: string;
  task: string;
  prompt: string;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  memoryCue: string;
  options: Array<{
    id: string;
    label: string;
    correct: boolean;
    feedback: string;
  }>;
};

type AnnotationIssueId = "clean" | "missing-label" | "loose-box" | "wrong-class";

type AnnotationCase = {
  id: string;
  title: string;
  objectLabel: string;
  classId: number;
  classLabel: string;
  box: Box;
  issue: AnnotationIssueId;
  prompt: string;
  impact: string;
  fix: string;
};

type ModelBlockId =
  | "input"
  | "backbone"
  | "feature-map"
  | "rpn"
  | "roi-head"
  | "dense-head"
  | "threshold"
  | "nms"
  | "blur-output";

type ModelBlock = {
  id: ModelBlockId;
  label: string;
  title: string;
  role: string;
  detail: string;
  interviewCue: string;
};

type ModelLabTarget = {
  mode: DetectorMode;
  title: string;
  subtitle: string;
  sequence: ModelBlockId[];
  success: string;
  hint: string;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
};

type ModelLabResult = {
  aligned: number;
  total: number;
  isComplete: boolean;
  isCorrect: boolean;
  firstMismatch?: {
    expected?: ModelBlockId;
    actual: ModelBlockId;
  };
  nextExpected?: ModelBlockId;
};

type SelectionScenarioId = "offline-privacy" | "live-preview" | "edge-device" | "hard-slice-audit";

type SelectionScenario = {
  id: SelectionScenarioId;
  title: string;
  context: string;
  productGoal: string;
  bestMode: DetectorMode;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  constraints: string[];
  tradeoffs: Array<{
    metric: string;
    oneStage: string;
    twoStage: string;
    decisionCue: string;
  }>;
  feedback: {
    correct: string;
    oneStage: string;
    twoStage: string;
  };
};

type EvaluationScenarioId = "recover-recall" | "clean-preview" | "audit-slices" | "threshold-sweep";
type EvaluationChoiceId = "strict" | "balanced" | "recall";

type EvaluationOption = {
  id: EvaluationChoiceId;
  label: string;
  threshold: number;
  iouThreshold: number;
  note: string;
};

type EvaluationScenario = {
  id: EvaluationScenarioId;
  title: string;
  mode: DetectorMode;
  prompt: string;
  goal: string;
  bestChoice: EvaluationChoiceId;
  simulatorLabel: string;
  memoryCue: string;
  interviewAnswer: string;
  options: EvaluationOption[];
};

type EvaluationSnapshot = {
  option: EvaluationOption;
  visibleCandidates: Detection[];
  finalDetections: Detection[];
  metrics: ReturnType<typeof scoreDetections>;
  missedObjects: string[];
};

type FeedbackLoopScenarioId =
  | "missed-tiny-face"
  | "shop-sign-false-positive"
  | "slice-regression"
  | "report-to-retrain";

type FeedbackLoopActionId =
  | "slice-data"
  | "threshold-only"
  | "negative-mining"
  | "release-gate"
  | "report-label-retrain"
  | "ship-average";

type FeedbackLoopScenario = {
  id: FeedbackLoopScenarioId;
  title: string;
  stage: string;
  prompt: string;
  productSignal: string;
  bestAction: FeedbackLoopActionId;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  memoryCue: string;
  interviewAnswer: string;
  loopPlan: string[];
  evidence: Array<{
    label: string;
    value: string;
    meaning: string;
  }>;
  choices: Array<{
    id: FeedbackLoopActionId;
    label: string;
    cue: string;
    feedback: string;
  }>;
};

type CapstoneScenarioId =
  | "interview-story"
  | "architecture-walkthrough"
  | "evaluation-defense"
  | "portfolio-review";

type CapstoneChoiceId =
  | "output-first"
  | "model-first"
  | "pipeline-linked"
  | "tools-list"
  | "risk-metrics"
  | "accuracy-only"
  | "portfolio-evidence"
  | "demo-only";

type CapstoneScenario = {
  id: CapstoneScenarioId;
  title: string;
  stage: string;
  prompt: string;
  bestChoice: CapstoneChoiceId;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  memoryCue: string;
  interviewAnswer: string;
  portfolioArtifact: string;
  answerShape: string[];
  choices: Array<{
    id: CapstoneChoiceId;
    label: string;
    cue: string;
    feedback: string;
  }>;
};

type TrainingSignalId = "wrong-class" | "loose-box" | "missing-label" | "split-leakage";
type TrainingSignalAnswerId = "class-loss" | "box-loss" | "background-signal" | "split-integrity";

type TrainingSignalScenario = {
  id: TrainingSignalId;
  title: string;
  sample: string;
  prompt: string;
  bestAnswer: TrainingSignalAnswerId;
  productRisk: string;
  repair: string;
  memoryCue: string;
  interviewAnswer: string;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  choices: Array<{
    id: TrainingSignalAnswerId;
    label: string;
    signal: string;
    feedback: string;
  }>;
};

type TrainingLoopCaseId = "underfit" | "overfit" | "early-stop" | "slice-gap";
type TrainingLoopActionId = "continue-training" | "regularize" | "stop-best" | "targeted-data";

type TrainingCurvePoint = {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  sliceRecall: number;
};

type TrainingLoopScenario = {
  id: TrainingLoopCaseId;
  title: string;
  pattern: string;
  prompt: string;
  bestAction: TrainingLoopActionId;
  diagnosis: string;
  repair: string;
  interviewAnswer: string;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  curve: TrainingCurvePoint[];
  choices: Array<{
    id: TrainingLoopActionId;
    label: string;
    cue: string;
    feedback: string;
  }>;
};

type MetricScenarioId = "iou-gate" | "confidence-threshold" | "pr-curve" | "map-ranking";

type MetricScenario = {
  id: MetricScenarioId;
  title: string;
  concept: string;
  prompt: string;
  bestChoice: string;
  memoryCue: string;
  interviewAnswer: string;
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  evidence: Array<{
    label: string;
    metric: string;
    meaning: string;
  }>;
  choices: Array<{
    id: string;
    label: string;
    cue: string;
    feedback: string;
  }>;
};

type RecallPromptId =
  | "category-output"
  | "data-missing-label"
  | "conv-features"
  | "rpn-purpose"
  | "selection-privacy"
  | "eval-slices";

type RecallPrompt = {
  id: RecallPromptId;
  stage: string;
  title: string;
  interviewerPrompt: string;
  answerShape: string[];
  memoryCue: string;
  durableMemory: string;
  transferPrompt: string;
  masteryChecks: string[];
  simulatorLabel: string;
  simulatorSettings: DemoSettings;
  topicId: TopicId;
  choices: Array<{
    id: string;
    label: string;
    correct: boolean;
    feedback: string;
  }>;
};

type MasteryRating = "again" | "hard" | "solid";

type MasteryRecord = {
  note: string;
  checked: string[];
  rating?: MasteryRating;
  reviews: number;
  updatedAt?: string;
};

type TopicId =
  | "requirements"
  | "objective"
  | "io"
  | "category"
  | "rpn"
  | "classifier"
  | "two-stage"
  | "one-stage"
  | "data"
  | "model-dev"
  | "selection"
  | "training-evals"
  | "blur";

const topics: Array<{ id: TopicId; label: string; icon: IconComponent }> = [
  { id: "requirements", label: "Requirements", icon: ShieldCheck },
  { id: "objective", label: "ML Objective", icon: Target },
  { id: "io", label: "Input Output", icon: Play },
  { id: "category", label: "ML Category", icon: Layers },
  { id: "rpn", label: "RPN", icon: GitBranch },
  { id: "classifier", label: "Classifier", icon: Target },
  { id: "two-stage", label: "Two-stage", icon: GitBranch },
  { id: "one-stage", label: "One-stage", icon: Zap },
  { id: "data", label: "Data Prep", icon: Database },
  { id: "model-dev", label: "Model Dev", icon: Layers },
  { id: "selection", label: "Selection", icon: Gauge },
  { id: "training-evals", label: "Training Evals", icon: CheckCircle2 },
  { id: "blur", label: "Blur", icon: SlidersHorizontal },
];

const pipelineSteps: Array<{ id: PipelineStep; label: string; detail: string }> = [
  { id: "input", label: "Input", detail: "Raw street scene" },
  { id: "detector", label: "Detector", detail: "Boxes, classes, scores" },
  { id: "nms", label: "NMS", detail: "Remove duplicates" },
  { id: "blur", label: "Blur", detail: "Protect before display" },
];

const learningContent: Record<
  TopicId,
  {
    title: string;
    body: string;
    bullets: string[];
    insight: string;
    interviewAnswer: string;
  }
> = {
  requirements: {
    title: "Privacy requirements",
    body:
      "The product requirement is not just to find interesting objects. It is to prevent users from seeing private identifiers before the image is served.",
    bullets: [
      "Detect visible human faces and license plates.",
      "Blur them offline so latency is not on the critical path.",
      "Allow users to report missed or incorrectly blurred regions.",
    ],
    insight:
      "This is a high-recall safety problem: a missed private object is usually worse than a small amount of over-blurring.",
    interviewAnswer:
      "I would first frame this as a privacy product problem. The ML system exists to find sensitive regions reliably before the image is displayed.",
  },
  objective: {
    title: "Turning privacy into an ML objective",
    body:
      "The business goal becomes an object-detection objective: predict where privacy-sensitive objects are and what class each one belongs to.",
    bullets: [
      "Localization is regression because box coordinates are numeric.",
      "Class prediction is classification because each box gets a label.",
      "A confidence score lets the system trade false positives against false negatives.",
    ],
    insight:
      "The model does not directly learn privacy. It learns a measurable proxy: bounding boxes for faces and plates.",
    interviewAnswer:
      "The ML objective is to predict a variable-size set of boxes, labels, and confidence scores. The product objective is privacy; the trainable proxy is object detection.",
  },
  io: {
    title: "Input and output",
    body:
      "The input is one image. The output is a set of detections, where each detection contains a box, class label, and confidence score.",
    bullets: [
      "An image may contain zero, one, or many objects.",
      "Each box is represented as x, y, width, and height.",
      "The blur renderer consumes boxes; it does not need to understand the pixels semantically.",
    ],
    insight:
      "Object detection is set prediction. The model must decide how many objects exist, not only what class is present.",
    interviewAnswer:
      "The input is an image tensor. The output is not one label; it is many structured predictions: box coordinates, class probabilities, and confidence scores.",
  },
  category: {
    title: "Choosing the ML category",
    body:
      "The blurring system needs both what the private object is and where it is. That makes object detection a better fit than plain classification.",
    bullets: [
      "Classification says whether an image contains a face or plate, but not where to blur.",
      "Segmentation could work, but it is often more expensive than boxes for this use case.",
      "Detection gives the blur renderer exactly what it needs: class, box, and confidence.",
    ],
    insight:
      "A strong ML interview answer starts with the output shape. If the product action needs locations, classification is usually not enough.",
    interviewAnswer:
      "I would choose object detection because the system must localize multiple faces and plates in one image. The output must be a set of boxes, not a single class.",
  },
  rpn: {
    title: "Region Proposal Network",
    body:
      "In a two-stage detector, the Region Proposal Network is the first stage. It scans shared convolutional feature maps and proposes regions that might contain objects.",
    bullets: [
      "The backbone converts the image into feature maps that preserve spatial structure.",
      "The RPN places anchors across those feature maps and scores each anchor as object-like or background.",
      "It also nudges anchor coordinates closer to likely object boundaries before the classifier stage sees them.",
    ],
    insight:
      "The RPN is not trying to name the object. It is mostly asking: where should the expensive classifier look next?",
    interviewAnswer:
      "For the blurring system, an RPN would propose candidate face and plate regions. Later stages decide whether each proposal is actually a face, plate, or background.",
  },
  classifier: {
    title: "Classifier and box refiner",
    body:
      "The second stage of a two-stage detector takes proposals and makes them more precise: it classifies each region and refines the box coordinates.",
    bullets: [
      "Region pooling turns differently sized proposals into fixed-size features.",
      "The classifier predicts face, license plate, or background probabilities.",
      "The box regressor tightens the proposal so the blur covers the real private object instead of the loose candidate.",
    ],
    insight:
      "This stage is where the detector changes from 'interesting rectangle' to 'this is a face at these coordinates.'",
    interviewAnswer:
      "I would describe the classifier stage as a decision and refinement stage: classify each proposal, adjust the box, then pass high-confidence predictions to NMS.",
  },
  "two-stage": {
    title: "Two-stage detector",
    body:
      "A two-stage network first proposes candidate regions, then classifies and refines each proposal.",
    bullets: [
      "Stage 1: a region proposal network scans for object-like areas.",
      "Stage 2: a classifier labels and refines those candidate boxes.",
      "This is often slower, but it can be accurate on small or difficult objects.",
    ],
    insight:
      "The first stage asks 'where should I look?' The second asks 'what is it, exactly?'",
    interviewAnswer:
      "I would consider a two-stage detector when small-object recall matters, for example far-away faces or partially visible plates, even if inference is slower.",
  },
  "one-stage": {
    title: "One-stage detector",
    body:
      "A one-stage network predicts locations and classes in one pass, often from grid cells or anchor boxes.",
    bullets: [
      "Location and class predictions are produced simultaneously.",
      "It is usually faster because there is no separate proposal step.",
      "Small objects can be harder when grid cells or anchors are coarse.",
    ],
    insight:
      "One-stage detection buys speed by collapsing the proposal and classifier stages into one dense prediction step.",
    interviewAnswer:
      "I would consider a one-stage detector when throughput and deployment simplicity matter. The tradeoff is that tiny or unusual objects may need extra tuning.",
  },
  data: {
    title: "Data preparation",
    body:
      "The model needs annotated images: every visible privacy object must have a class and a tight bounding box.",
    bullets: [
      "Split examples into training, validation, and test sets.",
      "Use augmentation to make the model robust to scale, lighting, weather, and camera angle.",
      "Track user reports because production misses reveal gaps in the training distribution.",
    ],
    insight:
      "Bad labels cap model quality. In privacy systems, annotation recall matters as much as model recall.",
    interviewAnswer:
      "I would invest heavily in label quality and edge-case coverage because missed labels teach the model that private objects are safe to ignore.",
  },
  "model-dev": {
    title: "Model development",
    body:
      "Model development is where we turn labeled data into a detector architecture: backbone, feature maps, detection head, losses, and post-processing.",
    bullets: [
      "Convolutional layers learn local patterns like edges, corners, text strokes, eyes, and plate shapes.",
      "Deeper layers combine local patterns into semantic features while keeping enough spatial layout for boxes.",
      "The detector head predicts class probabilities and box offsets, then NMS converts dense predictions into final boxes.",
    ],
    insight:
      "Convolutions are useful here because faces and plates are visual patterns whose location matters.",
    interviewAnswer:
      "I would explain the model as a convolutional backbone plus detection heads. The backbone extracts spatial features; the heads predict classes and coordinates.",
  },
  selection: {
    title: "Model selection",
    body:
      "Model selection is a product tradeoff, not just a leaderboard choice. The best detector depends on risk tolerance, latency, compute, and miss cost.",
    bullets: [
      "Two-stage models may be attractive when privacy misses are very costly and small-object recall is hard.",
      "One-stage models may be attractive when the system must process large image volumes quickly.",
      "The chosen threshold should reflect the product: privacy systems often prefer higher recall even with some extra blur.",
    ],
    insight:
      "The right model is the one that satisfies the product constraint, not the one with the prettiest single metric.",
    interviewAnswer:
      "I would compare candidate models by recall on faces and plates, latency, cost, edge-case behavior, and ease of deployment.",
  },
  "training-evals": {
    title: "Training and evaluation",
    body:
      "Training teaches the detector to predict boxes and labels. Evaluation tells us whether the model is safe enough for the blurring product.",
    bullets: [
      "Training combines classification loss for labels and localization loss for box coordinates.",
      "Validation tunes confidence thresholds, IoU thresholds, augmentation, and NMS behavior.",
      "Evaluation should inspect false negatives by scenario: small faces, angled plates, blur, night scenes, occlusion, and unusual geography.",
    ],
    insight:
      "For privacy, aggregate accuracy is not enough. You need error analysis on the misses that would expose people.",
    interviewAnswer:
      "I would report precision, recall, mAP, latency, and false-negative slices. Then I would use user reports and audits to build the next training set.",
  },
  blur: {
    title: "The blur renderer",
    body:
      "After detection, the renderer expands each accepted box and modifies only that region before the image is shown.",
    bullets: [
      "Padding helps cover loose boxes or slight detector errors.",
      "Gaussian blur hides detail while preserving scene context.",
      "Pixelation or solid blocks can be stronger when privacy risk is high.",
    ],
    insight:
      "Blurring is downstream of detection. If the box is wrong, even a strong blur may protect the wrong pixels.",
    interviewAnswer:
      "I would keep blur rendering separate from detection: the model predicts boxes, and the renderer expands and anonymizes those regions before serving the image.",
  },
};

const guidedDemos: Record<
  TopicId,
  {
    title: string;
    intent: string;
    watch: string[];
    settings: DemoSettings;
  }
> = {
  requirements: {
    title: "Privacy-first baseline",
    intent: "Show the system in detector mode with ground truth hidden, like a production model would see it.",
    watch: [
      "The system has to find every face and plate before blur can happen.",
      "The model sees pixels, not privacy as a human concept.",
    ],
    settings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  objective: {
    title: "Boxes, labels, scores",
    intent: "Focus on the detector output that turns the privacy goal into a measurable ML target.",
    watch: [
      "Each prediction has a class label, a box, and a confidence score.",
      "The blur renderer can only act on the boxes that survive filtering.",
    ],
    settings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  io: {
    title: "Input-to-output contract",
    intent: "Compare the raw image stage with the detector stage to see why the output is a set of boxes.",
    watch: [
      "The input is one image, but the output can contain many detections.",
      "This output shape is why detection is more structured than classification.",
    ],
    settings: {
      step: "input",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  category: {
    title: "Why detection wins",
    intent: "Show the exact moment where location matters more than a single image-level label.",
    watch: [
      "A classification answer would not tell the canvas where to blur.",
      "The box coordinates are the bridge between ML prediction and product action.",
    ],
    settings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
  },
  rpn: {
    title: "Proposal-heavy view",
    intent: "Lower the confidence threshold so candidate proposals and duplicates become visible.",
    watch: [
      "The RPN-like candidates include duplicate boxes around the same private object.",
      "This stage is broad on purpose: it is trying not to miss possible objects.",
    ],
    settings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.35,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  classifier: {
    title: "Classifier/refiner output",
    intent: "Use the two-stage detector at a normal threshold so stronger classified boxes stand out.",
    watch: [
      "Higher-confidence classifier boxes are tighter than loose proposals.",
      "The classifier/refiner converts proposals into named privacy objects.",
    ],
    settings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  "two-stage": {
    title: "Two-stage tradeoff",
    intent: "Use the two-stage detector and inspect the cleaned boxes after NMS.",
    watch: [
      "The far face is kept because this simulated two-stage detector is better at small objects.",
      "NMS removes duplicate proposals before the blur renderer runs.",
    ],
    settings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  "one-stage": {
    title: "One-stage speed tradeoff",
    intent: "Switch to one-stage mode and watch how dense predictions behave at the same threshold.",
    watch: [
      "The model predicts boxes directly instead of using a separate proposal stage.",
      "The small far-away face is harder at the default confidence threshold.",
    ],
    settings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
  },
  data: {
    title: "Label quality check",
    intent: "Turn on ground truth so you can compare labels against predicted boxes.",
    watch: [
      "Training data would need tight boxes around all four private objects.",
      "If the labels miss tiny faces or angled plates, evaluation will look better than reality.",
    ],
    settings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
  },
  "model-dev": {
    title: "Detector-head behavior",
    intent: "Show candidate boxes from feature-map evidence before post-processing removes duplicates.",
    watch: [
      "The canvas shows the detector head making multiple spatial guesses.",
      "Thresholding and NMS are downstream choices layered on top of model outputs.",
    ],
    settings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  selection: {
    title: "Model selection comparison",
    intent: "Use the one-stage detector with ground truth so the speed/recall tradeoff is visible.",
    watch: [
      "The one-stage path is simpler, but can miss smaller privacy objects at stricter thresholds.",
      "Model selection should be judged against privacy risk, not only speed.",
    ],
    settings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
  },
  "training-evals": {
    title: "Evaluation stress test",
    intent: "Use stricter one-stage filtering so false negatives become easier to reason about.",
    watch: [
      "Recall drops when real private objects are filtered out or missed.",
      "False negatives matter more than a tidy aggregate metric in privacy systems.",
    ],
    settings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
  },
  blur: {
    title: "Final privacy output",
    intent: "Move to the blur stage and show how report corrections can force missed boxes into the output.",
    watch: [
      "The renderer expands each kept box before applying the privacy filter.",
      "Reports represent a production feedback loop for misses.",
    ],
    settings: {
      step: "blur",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      blurMethod: "gaussian",
      showTruth: false,
      reportedIds: ["report-face-far"],
    },
  },
};

const practiceChallenges: Record<TopicId, PracticeChallenge> = {
  requirements: {
    kind: "choice",
    title: "Spot the privacy risk",
    prompt: "Which error should a privacy blurring system usually fear most?",
    memoryCue: "Privacy systems usually tune toward recall because missed private objects are costly.",
    choices: [
      {
        id: "false-negative",
        label: "False negative: a real face or plate is not blurred.",
        correct: true,
        feedback: "Right. A missed private object can expose someone, so recall is the first safety pressure.",
      },
      {
        id: "false-positive",
        label: "False positive: harmless pixels get blurred.",
        correct: false,
        feedback: "Over-blurring can hurt quality, but it is usually less risky than exposing a face or plate.",
      },
      {
        id: "offline-latency",
        label: "A slower offline detector.",
        correct: false,
        feedback: "Latency matters, but this system can blur offline before serving images. Exposure risk comes first.",
      },
    ],
  },
  objective: {
    kind: "choice",
    title: "Name the prediction target",
    prompt: "What should the model output so the renderer knows what to blur?",
    memoryCue: "Product goal: privacy. ML proxy: boxes, labels, and scores.",
    choices: [
      {
        id: "structured-detections",
        label: "Bounding boxes, class labels, and confidence scores.",
        correct: true,
        feedback: "Exactly. The renderer needs locations, object type, and confidence to decide what gets blurred.",
      },
      {
        id: "image-label",
        label: "One image-level label saying whether the scene contains a face.",
        correct: false,
        feedback: "That is classification. It does not tell the blur renderer where the private object is.",
      },
      {
        id: "blurred-image",
        label: "A fully blurred image directly from the model.",
        correct: false,
        feedback: "Possible in theory, but this app separates detection from rendering so the pipeline is inspectable.",
      },
    ],
  },
  io: {
    kind: "choice",
    title: "Think in output shapes",
    prompt: "Why is the detector output not just one value?",
    memoryCue: "Detection is set prediction: zero, one, or many objects can appear.",
    choices: [
      {
        id: "variable-set",
        label: "One image can contain a variable-size set of faces and plates.",
        correct: true,
        feedback: "Right. The model must predict how many objects exist and where each one is.",
      },
      {
        id: "fixed-class",
        label: "Every street image always has exactly one private object.",
        correct: false,
        feedback: "The count changes by image. That is why the output is a set, not a single fixed label.",
      },
      {
        id: "single-score",
        label: "The only output needed is an overall privacy risk score.",
        correct: false,
        feedback: "A risk score cannot tell the renderer which pixels to hide.",
      },
    ],
  },
  category: {
    kind: "choice",
    title: "Choose the ML category",
    prompt: "You need to blur each face and plate separately. Which ML category fits best?",
    memoryCue: "Choose the category by asking what output the product action needs.",
    choices: [
      {
        id: "detection",
        label: "Object detection.",
        correct: true,
        feedback: "Yes. Detection gives class plus location for multiple objects in one image.",
      },
      {
        id: "classification",
        label: "Image classification.",
        correct: false,
        feedback: "Classification can say a face exists, but cannot tell the renderer where to blur.",
      },
      {
        id: "forecasting",
        label: "Time-series forecasting.",
        correct: false,
        feedback: "Forecasting predicts future values over time. This is a spatial vision problem.",
      },
    ],
  },
  rpn: {
    kind: "simulator",
    title: "Make proposals broad",
    prompt: "Start from the normal detector view, then lower the confidence threshold until the broad RPN-style proposal set appears.",
    goal: "Two-stage detector, Detector stage, confidence at 40% or lower, and 7 visible candidates.",
    memoryCue: "The proposal stage is allowed to be broad because the next stage can clean it up.",
    startLabel: "Start RPN practice",
    startSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
    checkId: "rpn-proposals",
    success: "Good. You made the detector show broad proposals, including duplicates and one false positive candidate.",
    hint: "Use the confidence slider. The RPN-like false positive appears when the threshold is low enough.",
  },
  classifier: {
    kind: "choice",
    title: "Separate proposal from decision",
    prompt: "What does the two-stage classifier/refiner do after proposals are created?",
    memoryCue: "RPN asks where to look. The classifier asks what it is and tightens the box.",
    choices: [
      {
        id: "classify-refine",
        label: "Classify each proposal and refine its box coordinates.",
        correct: true,
        feedback: "Correct. This turns loose candidate regions into named privacy boxes.",
      },
      {
        id: "draw-scene",
        label: "Draw the street scene and blur the pixels.",
        correct: false,
        feedback: "That is rendering. The classifier/refiner still lives inside the detection model.",
      },
      {
        id: "collect-labels",
        label: "Collect new training labels from users.",
        correct: false,
        feedback: "Reports can feed retraining later, but the classifier/refiner is an inference-time model stage.",
      },
    ],
  },
  "two-stage": {
    kind: "choice",
    title: "Defend the slower model",
    prompt: "When would you seriously consider a two-stage detector for this product?",
    memoryCue: "Two-stage can be worth it when small-object misses are expensive.",
    choices: [
      {
        id: "small-recall",
        label: "When far-away faces and small plates are costly to miss.",
        correct: true,
        feedback: "Yes. Privacy recall can justify extra compute when misses are risky.",
      },
      {
        id: "always-fastest",
        label: "When the only goal is maximum throughput.",
        correct: false,
        feedback: "Throughput tends to favor one-stage models. Two-stage is usually the accuracy/recall argument.",
      },
      {
        id: "no-boxes",
        label: "When the product does not need object locations.",
        correct: false,
        feedback: "If locations are unnecessary, this might not be detection at all.",
      },
    ],
  },
  "one-stage": {
    kind: "simulator",
    title: "Create the speed tradeoff",
    prompt: "Start from a two-stage cleaned view. Switch to one-stage and make the missed small face visible with ground truth.",
    goal: "One-stage mode, NMS stage, truth visible, and at least one false negative.",
    memoryCue: "One-stage is fast, but small objects can be easier to lose at stricter thresholds.",
    startLabel: "Start one-stage practice",
    startSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    checkId: "one-stage-miss",
    success: "Yes. You created a clear one-stage failure case: the truth overlay exposes a missed private object.",
    hint: "Switch to one-stage mode and keep the threshold strict enough that the small far face drops out.",
  },
  data: {
    kind: "choice",
    title: "Catch the label trap",
    prompt: "Which data problem most directly teaches the model to miss private objects?",
    memoryCue: "Bad labels cap model quality. Missing labels are especially harmful for recall.",
    choices: [
      {
        id: "missed-labels",
        label: "Tiny faces or angled plates are visible but left unlabeled.",
        correct: true,
        feedback: "Right. The model can learn those visible private objects are background.",
      },
      {
        id: "large-dataset",
        label: "The dataset contains many cities and lighting conditions.",
        correct: false,
        feedback: "That kind of variety is usually helpful if labels are consistent.",
      },
      {
        id: "separate-test",
        label: "The team keeps a separate test set.",
        correct: false,
        feedback: "A separate test set protects evaluation integrity. It is not the recall trap.",
      },
    ],
  },
  "model-dev": {
    kind: "choice",
    title: "Place the convolution",
    prompt: "Why do convolutional layers make sense for this blurring detector?",
    memoryCue: "Convolutions learn local visual patterns while preserving where evidence appears.",
    choices: [
      {
        id: "spatial-features",
        label: "They learn spatial features like eyes, text strokes, edges, and plate shapes.",
        correct: true,
        feedback: "Exactly. Detection needs visual features and location information.",
      },
      {
        id: "ignore-location",
        label: "They remove all location information so only image-level meaning remains.",
        correct: false,
        feedback: "Detection depends on location. The feature maps must retain spatial layout.",
      },
      {
        id: "replace-evals",
        label: "They remove the need for validation and error analysis.",
        correct: false,
        feedback: "Architecture does not replace evaluation. You still need metrics and miss analysis.",
      },
    ],
  },
  selection: {
    kind: "choice",
    title: "Make the model-selection call",
    prompt: "What should decide between a one-stage and two-stage detector?",
    memoryCue: "Model selection is a product tradeoff, not a leaderboard reflex.",
    choices: [
      {
        id: "product-constraints",
        label: "Recall, latency, cost, edge cases, and deployment constraints.",
        correct: true,
        feedback: "Yes. The best model is the one that satisfies the product risk and operating constraints.",
      },
      {
        id: "single-metric",
        label: "Whichever model has the best single aggregate metric.",
        correct: false,
        feedback: "A single score can hide misses in important slices like tiny faces or angled plates.",
      },
      {
        id: "newest",
        label: "Whichever architecture is newest.",
        correct: false,
        feedback: "Novelty is not a deployment criterion. The product constraints decide.",
      },
    ],
  },
  "training-evals": {
    kind: "simulator",
    title: "Recover recall by tuning",
    prompt: "Start from a strict one-stage evaluation view, then tune the threshold until recall recovers.",
    goal: "One-stage mode, NMS stage, truth visible, and zero false negatives.",
    memoryCue: "Thresholds move precision and recall. In privacy, you often lower the threshold to recover misses, then manage extra blur.",
    startLabel: "Start eval practice",
    startSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    checkId: "recover-recall",
    success: "Nice. Recall is back to 100%, but watch the false positives: that is the threshold tradeoff.",
    hint: "Lower the confidence threshold enough to include the small far face. The target is zero false negatives.",
  },
  blur: {
    kind: "simulator",
    title: "Use the report loop",
    prompt: "Start from a strict detector that misses a private object, then use a report correction and move to the blur output.",
    goal: "Blur stage with at least one report correction included.",
    memoryCue: "Production reports are not just complaints; they are a feedback loop for today and training data for tomorrow.",
    startLabel: "Start report practice",
    startSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
      reportedIds: [],
    },
    checkId: "report-loop",
    success: "Good. You used the production feedback loop to force a missed privacy box into the blur output.",
    hint: "Use the user report buttons in the controls panel. Adding a report should move the canvas to the blur stage.",
  },
};

const lifecycleMissions: LifecycleMission[] = [
  {
    id: "category",
    label: "1. Category",
    concept: "Choosing the right ML category",
    task: "Given the product action, choose the model output shape.",
    prompt: "A street-image product must hide every visible face and license plate. What ML category should you defend first in an interview?",
    simulatorLabel: "Load category view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue: "Start with the output shape. If the product action needs locations, plain classification is usually not enough.",
    options: [
      {
        id: "detection",
        label: "Object detection, because the output needs class plus location for multiple objects.",
        correct: true,
        feedback: "Yes. The renderer needs boxes, labels, and scores so it can blur only the private regions.",
      },
      {
        id: "classification",
        label: "Image classification, because the image either contains privacy risk or it does not.",
        correct: false,
        feedback: "Classification misses the location requirement. It cannot tell the renderer where to blur.",
      },
      {
        id: "clustering",
        label: "Unsupervised clustering, because the model can discover faces and plates by itself.",
        correct: false,
        feedback: "This is a supervised detection problem because you need labeled boxes and measurable localization quality.",
      },
    ],
  },
  {
    id: "data",
    label: "2. Data",
    concept: "Data preparation",
    task: "Decide what to fix in the dataset before blaming architecture.",
    prompt: "Users report missed tiny faces at long distance, but aggregate validation looks fine. What data move should you make first?",
    simulatorLabel: "Load label QA view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue: "Label quality and slice coverage set the ceiling. Missed labels can teach the model that private objects are background.",
    options: [
      {
        id: "slice-audit",
        label: "Audit labels and evaluation slices for tiny, angled, occluded, and low-light privacy objects.",
        correct: true,
        feedback: "Right. You need to know whether the training and validation data actually cover the failure mode.",
      },
      {
        id: "raise-threshold",
        label: "Raise the confidence threshold so only very certain detections are shown.",
        correct: false,
        feedback: "That usually reduces recall further. It hides weak detections instead of fixing the data gap.",
      },
      {
        id: "delete-hard",
        label: "Remove difficult examples so the training set is cleaner.",
        correct: false,
        feedback: "That makes the model less prepared for production. Hard examples are exactly what privacy QA needs.",
      },
    ],
  },
  {
    id: "development",
    label: "3. Model",
    concept: "Model development",
    task: "Assemble the detector pipeline from pixels to final boxes.",
    prompt: "Which architecture story correctly explains how the detector turns pixels into blur-ready boxes?",
    simulatorLabel: "Load model-dev view",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: false,
    },
    memoryCue: "Convolutions produce spatial evidence; heads predict classes and box offsets; thresholding and NMS clean the output.",
    options: [
      {
        id: "stack",
        label: "Backbone convolutional features -> detector heads -> class scores and box offsets -> thresholding and NMS.",
        correct: true,
        feedback: "Exactly. That is the model-development chain you should be able to say out loud.",
      },
      {
        id: "label-only",
        label: "Image label -> blur renderer -> bounding boxes.",
        correct: false,
        feedback: "That reverses the dependency. The renderer needs boxes before it can blur.",
      },
      {
        id: "nms-first",
        label: "NMS -> convolutional layers -> confidence threshold -> class labels.",
        correct: false,
        feedback: "NMS is post-processing. It cannot run until the detector has proposed boxes.",
      },
    ],
  },
  {
    id: "selection",
    label: "4. Selection",
    concept: "Model selection",
    task: "Make a product-aware tradeoff instead of chasing one metric.",
    prompt: "You can blur images offline, and missed small objects are high risk. How should you select between one-stage and two-stage candidates?",
    simulatorLabel: "Load selection view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue: "Model selection is a constraint decision: recall, latency, cost, deployment simplicity, and edge-case behavior.",
    options: [
      {
        id: "constraint-eval",
        label: "Compare recall on hard privacy slices, latency/cost, and deployment constraints before choosing.",
        correct: true,
        feedback: "Yes. If offline latency is acceptable, stronger small-object recall may justify a heavier model.",
      },
      {
        id: "fastest",
        label: "Choose the fastest model, because production systems should always optimize throughput first.",
        correct: false,
        feedback: "Throughput matters, but privacy risk changes the weighting. False negatives can be more costly.",
      },
      {
        id: "highest-precision",
        label: "Choose the model with the highest precision only.",
        correct: false,
        feedback: "High precision can still hide false negatives. Privacy selection must inspect recall and misses.",
      },
    ],
  },
  {
    id: "evaluation",
    label: "5. Evaluation",
    concept: "Training and evaluation",
    task: "Explain the metric story after observing a miss.",
    prompt: "A demo has 100% precision but misses the far face. What should you say in an interview?",
    simulatorLabel: "Load eval stress view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue: "A privacy eval must explain false negatives by scenario, not only aggregate accuracy.",
    options: [
      {
        id: "recall-slices",
        label: "Precision is clean, but recall failed; inspect false-negative slices and tune threshold/model/data.",
        correct: true,
        feedback: "Right. The interview answer should name recall, false negatives, slices, and the next improvement loop.",
      },
      {
        id: "ship",
        label: "Ship it, because precision is perfect.",
        correct: false,
        feedback: "Perfect precision does not protect missed people. The far face is a privacy failure.",
      },
      {
        id: "ignore-slices",
        label: "Report only the aggregate metric because slice analysis is too detailed.",
        correct: false,
        feedback: "Slice analysis is where the real privacy failures show up: distance, angle, night, occlusion, geography.",
      },
    ],
  },
];

const annotationIssueLabels: Record<AnnotationIssueId, string> = {
  clean: "Good label",
  "missing-label": "Missing label",
  "loose-box": "Loose box",
  "wrong-class": "Wrong class",
};

const annotationIssueHints: Record<AnnotationIssueId, string> = {
  clean: "Class is right and the box is tight.",
  "missing-label": "A real private object is present but absent from the labels.",
  "loose-box": "The box includes too much background or misses object boundaries.",
  "wrong-class": "The box exists, but the semantic class is incorrect.",
};

const annotationIssueOrder: AnnotationIssueId[] = [
  "clean",
  "missing-label",
  "loose-box",
  "wrong-class",
];

const annotationCases: AnnotationCase[] = [
  {
    id: "tight-face",
    title: "Near face label",
    objectLabel: "Pedestrian face",
    classId: 0,
    classLabel: "face",
    box: { x: 392, y: 198, w: 46, h: 52 },
    issue: "clean",
    prompt: "The label tightly covers the visible face and uses the right privacy class.",
    impact: "Clean labels teach the detector what a true positive looks like and help box regression learn tight localization.",
    fix: "Keep it. This is a useful supervised example for both class prediction and bounding-box regression.",
  },
  {
    id: "missing-far-face",
    title: "Far face missed in labels",
    objectLabel: "Small distant face",
    classId: 0,
    classLabel: "face",
    box: { x: 785, y: 213, w: 25, h: 28 },
    issue: "missing-label",
    prompt: "A QA reviewer can see a tiny face, but the training annotation file has no box for it.",
    impact: "Missing labels can teach the model that a real face is background, which directly hurts recall on small-object slices.",
    fix: "Add the missing face box, then make sure tiny and distant faces are represented in validation and test slices.",
  },
  {
    id: "loose-plate",
    title: "Loose license plate box",
    objectLabel: "Parked car plate",
    classId: 1,
    classLabel: "licensePlate",
    box: { x: 172, y: 300, w: 124, h: 55 },
    issue: "loose-box",
    prompt: "The class is right, but the box includes a large chunk of bumper and road around the plate.",
    impact: "Loose boxes make IoU noisy and train the box-regression head to localize privacy objects imprecisely.",
    fix: "Tighten the box around the visible plate characters and plate boundary before using the sample for training.",
  },
  {
    id: "wrong-class-sign",
    title: "Street sign marked as plate",
    objectLabel: "Shop sign text",
    classId: 1,
    classLabel: "licensePlate",
    box: { x: 592, y: 126, w: 122, h: 40 },
    issue: "wrong-class",
    prompt: "The box surrounds a sign with text, but the annotation class says license plate.",
    impact: "Wrong-class labels create class confusion, increasing false positives and weakening the detector's class head.",
    fix: "Remove the privacy label or relabel it with the correct non-private class if your dataset tracks background objects.",
  },
];

const modelBlocks: Record<ModelBlockId, ModelBlock> = {
  input: {
    id: "input",
    label: "Input",
    title: "Street image pixels",
    role: "Raw image tensor",
    detail: "The model starts with pixel values shaped like height x width x color channels.",
    interviewCue: "Start with the input tensor, then explain how later layers preserve enough spatial layout for boxes.",
  },
  backbone: {
    id: "backbone",
    label: "Backbone",
    title: "Convolutional layers",
    role: "Visual feature extractor",
    detail: "Convolutions scan local neighborhoods to learn edges, curves, text strokes, faces, and plate-like patterns.",
    interviewCue: "Convolutions reuse the same filters across the image, so they can detect a pattern wherever it appears.",
  },
  "feature-map": {
    id: "feature-map",
    label: "Feature maps",
    title: "Spatial evidence grid",
    role: "Where visual evidence lives",
    detail: "Feature maps keep a rough grid of where strong visual evidence appears, which detection heads can convert into boxes.",
    interviewCue: "Classification can collapse location; detection must keep location enough to predict coordinates.",
  },
  rpn: {
    id: "rpn",
    label: "RPN",
    title: "Region Proposal Network",
    role: "Two-stage proposal generator",
    detail: "The RPN scores anchor boxes as object-like or background and adjusts them toward likely object boundaries.",
    interviewCue: "In two-stage detectors, the RPN asks where an object might be before the classifier asks what it is.",
  },
  "roi-head": {
    id: "roi-head",
    label: "ROI head",
    title: "Classifier and box refiner",
    role: "Two-stage class + box head",
    detail: "The second stage classifies each proposal as face, plate, or background and refines the box coordinates.",
    interviewCue: "This is where two-stage detectors spend extra compute to improve proposal quality.",
  },
  "dense-head": {
    id: "dense-head",
    label: "Dense head",
    title: "One-stage detector head",
    role: "Grid-level class + box predictor",
    detail: "A one-stage head predicts classes and box offsets directly across many grid cells or anchors.",
    interviewCue: "One-stage detectors skip a separate proposal stage, which usually makes them faster and simpler.",
  },
  threshold: {
    id: "threshold",
    label: "Threshold",
    title: "Confidence filtering",
    role: "Score gate",
    detail: "Low-confidence predictions are removed before duplicate cleanup, trading recall against precision.",
    interviewCue: "In privacy systems, threshold tuning is a recall decision, not only a cleanliness decision.",
  },
  nms: {
    id: "nms",
    label: "NMS",
    title: "Non-max suppression",
    role: "Duplicate removal",
    detail: "NMS keeps the highest-scoring box and removes nearby boxes that overlap too much.",
    interviewCue: "NMS is post-processing; it cannot run until the model has predicted scored boxes.",
  },
  "blur-output": {
    id: "blur-output",
    label: "Blur",
    title: "Privacy renderer",
    role: "Downstream product action",
    detail: "The renderer expands the kept boxes and applies blur, pixelation, or a block mask before display.",
    interviewCue: "The blur step is only as good as the detector boxes it receives.",
  },
};

const modelBlockOrder: ModelBlockId[] = [
  "input",
  "backbone",
  "feature-map",
  "rpn",
  "roi-head",
  "dense-head",
  "threshold",
  "nms",
  "blur-output",
];

const modelLabTargets: Record<DetectorMode, ModelLabTarget> = {
  "two-stage": {
    mode: "two-stage",
    title: "Build the two-stage detector",
    subtitle: "This path uses proposals first, then a classifier/refiner before thresholding and NMS.",
    sequence: ["input", "backbone", "feature-map", "rpn", "roi-head", "threshold", "nms", "blur-output"],
    success:
      "Good. You built the two-stage inference path: features create proposals, the ROI head classifies and refines them, then post-processing prepares blur-ready boxes.",
    hint: "Two-stage means proposal stage before classifier/refiner. The dense one-stage head is the distractor here.",
    simulatorLabel: "Load two-stage model view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.42,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
  "one-stage": {
    mode: "one-stage",
    title: "Build the one-stage detector",
    subtitle: "This path predicts class scores and box offsets directly from dense feature locations.",
    sequence: ["input", "backbone", "feature-map", "dense-head", "threshold", "nms", "blur-output"],
    success:
      "Good. You built the one-stage inference path: convolutional features feed a dense head directly, then thresholding and NMS clean the box set.",
    hint: "One-stage skips the RPN and ROI classifier/refiner. The dense head predicts boxes and classes directly.",
    simulatorLabel: "Load one-stage model view",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: false,
    },
  },
};

const selectionScenarios: SelectionScenario[] = [
  {
    id: "offline-privacy",
    title: "Offline street imagery archive",
    context:
      "Images are processed before publication. The company can afford more compute, but missed faces or plates are unacceptable.",
    productGoal: "Prioritize privacy recall on small and difficult objects.",
    bestMode: "two-stage",
    simulatorLabel: "Load high-recall selection view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.42,
      iouThreshold: 0.45,
      showTruth: true,
    },
    constraints: [
      "False negatives are high risk",
      "Offline latency is acceptable",
      "Tiny faces and angled plates matter",
    ],
    tradeoffs: [
      {
        metric: "Recall",
        oneStage: "Good baseline, but small-object misses are more likely.",
        twoStage: "Usually stronger for proposal-heavy small-object recall.",
        decisionCue: "Privacy risk makes recall the leading criterion.",
      },
      {
        metric: "Latency",
        oneStage: "Faster throughput.",
        twoStage: "Slower because proposals and ROI heads add compute.",
        decisionCue: "Batch processing can absorb extra latency.",
      },
      {
        metric: "Slice risk",
        oneStage: "Needs careful tuning for distant faces.",
        twoStage: "Better candidate when hard slices dominate risk.",
        decisionCue: "Choose by failure slices, not only average speed.",
      },
    ],
    feedback: {
      correct:
        "Yes. For offline privacy protection, the stronger recall story can justify a heavier two-stage detector.",
      oneStage:
        "Not for this scenario. One-stage speed is attractive, but the product gives you room to spend compute on recall.",
      twoStage:
        "Yes. You are matching model choice to false-negative cost and batch-processing constraints.",
    },
  },
  {
    id: "live-preview",
    title: "Live map preview",
    context:
      "A user pans through preview imagery interactively. The system can do secondary review later, but first response must feel fast.",
    productGoal: "Keep latency low while maintaining reasonable privacy coverage.",
    bestMode: "one-stage",
    simulatorLabel: "Load fast preview view",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: false,
    },
    constraints: [
      "Interactive latency matters",
      "Throughput is important",
      "A later offline pass can catch hard misses",
    ],
    tradeoffs: [
      {
        metric: "Latency",
        oneStage: "Usually best for fast dense prediction.",
        twoStage: "Extra proposal/refiner stage costs time.",
        decisionCue: "The product is user-facing and interactive.",
      },
      {
        metric: "Recall",
        oneStage: "Acceptable if paired with review and conservative thresholds.",
        twoStage: "Better for hard tiny objects.",
        decisionCue: "A later pass reduces the risk of choosing speed first.",
      },
      {
        metric: "Deployment",
        oneStage: "Simpler to scale for preview traffic.",
        twoStage: "Heavier serving footprint.",
        decisionCue: "Preview systems often value serving simplicity.",
      },
    ],
    feedback: {
      correct:
        "Yes. For a live preview, one-stage can be the right first-pass detector if a slower safety pass exists later.",
      oneStage:
        "Yes. You are choosing the architecture that best matches the low-latency product surface.",
      twoStage:
        "Too heavy for the stated first-pass preview. Two-stage may still belong in a later offline safety pass.",
    },
  },
  {
    id: "edge-device",
    title: "Edge-device upload filter",
    context:
      "Images are screened on a constrained device before upload. Memory, battery, and model size matter.",
    productGoal: "Choose a model that can run locally with predictable cost.",
    bestMode: "one-stage",
    simulatorLabel: "Load edge-friendly view",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.45,
      iouThreshold: 0.45,
      showTruth: true,
    },
    constraints: [
      "Limited compute and memory",
      "Battery cost matters",
      "Fast local response is required",
    ],
    tradeoffs: [
      {
        metric: "Cost",
        oneStage: "Lower serving and device cost.",
        twoStage: "Higher compute and memory pressure.",
        decisionCue: "Deployment constraints can dominate leaderboard scores.",
      },
      {
        metric: "Recall",
        oneStage: "May need lower threshold and more blur padding.",
        twoStage: "Potentially better, but may not fit the device budget.",
        decisionCue: "You may compensate with thresholds and review.",
      },
      {
        metric: "Operations",
        oneStage: "Simpler model path for edge rollout.",
        twoStage: "More moving parts to optimize.",
        decisionCue: "A deployable model beats an impractical model.",
      },
    ],
    feedback: {
      correct:
        "Yes. On constrained devices, a one-stage detector is often the practical model-selection choice.",
      oneStage:
        "Yes. You are balancing privacy coverage against real deployment limits instead of choosing in a vacuum.",
      twoStage:
        "Probably not here. Higher recall is useful, but this scenario makes compute, memory, and battery first-class constraints.",
    },
  },
  {
    id: "hard-slice-audit",
    title: "Hard-slice privacy audit",
    context:
      "An audit found missed tiny faces at long distance and angled plates at night. The release is blocked until those slices improve.",
    productGoal: "Improve recall where the current model fails.",
    bestMode: "two-stage",
    simulatorLabel: "Load hard-slice audit view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.38,
      iouThreshold: 0.45,
      showTruth: true,
    },
    constraints: [
      "Known false-negative slice",
      "Release depends on recall improvement",
      "Extra compute is acceptable for audit recovery",
    ],
    tradeoffs: [
      {
        metric: "Slice recall",
        oneStage: "May recover with tuning, but the failure mode is already known.",
        twoStage: "A strong candidate for hard small-object recovery.",
        decisionCue: "Known false negatives should steer model selection.",
      },
      {
        metric: "Precision",
        oneStage: "Can stay clean at strict thresholds, but may miss.",
        twoStage: "May add candidates, then NMS/thresholding manage noise.",
        decisionCue: "For privacy, extra blur is often cheaper than exposure.",
      },
      {
        metric: "Validation",
        oneStage: "Keep as a baseline.",
        twoStage: "Compare directly on the blocked slices.",
        decisionCue: "The final choice must be slice-backed, not theoretical.",
      },
    ],
    feedback: {
      correct:
        "Yes. For a blocked hard-slice audit, choose the candidate most likely to recover recall and prove it slice by slice.",
      oneStage:
        "Not as the first recovery bet. Keep it as a baseline, but the scenario points toward a stronger hard-slice detector.",
      twoStage:
        "Yes. You are using the observed failure mode to choose the model, which is the right interview framing.",
    },
  },
];

const trainingSignalScenarios: TrainingSignalScenario[] = [
  {
    id: "wrong-class",
    title: "Wrong class label",
    sample: "A license plate box is annotated as face.",
    prompt:
      "During training, the pixels look like a plate, but the target label says face. Which training signal is most directly corrupted?",
    bestAnswer: "class-loss",
    productRisk:
      "The detector can learn the wrong category boundary, so future plates may receive weak or confused scores.",
    repair: "Correct the class label before the sample reaches training or evaluation.",
    memoryCue: "Class loss teaches what the object is. Box loss teaches where it is.",
    interviewAnswer:
      "I would call this a classification-label problem: the box may localize the object, but the class target teaches the wrong semantic output.",
    simulatorLabel: "Load class-label training view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "class-loss",
        label: "Class label signal",
        signal: "classification loss",
        feedback:
          "Correct. The class target is wrong, so the model is rewarded for calling plate-like pixels a face.",
      },
      {
        id: "box-loss",
        label: "Box coordinate signal",
        signal: "localization loss",
        feedback:
          "Not the main issue. The box could be spatially fine while the class target is still wrong.",
      },
      {
        id: "background-signal",
        label: "Missing-object signal",
        signal: "background/objectness",
        feedback:
          "That is the failure mode for missing labels. Here the object is labeled, but with the wrong class.",
      },
      {
        id: "split-integrity",
        label: "Split integrity",
        signal: "evaluation leakage",
        feedback:
          "Split integrity matters later, but this sample is corrupt before the split question begins.",
      },
    ],
  },
  {
    id: "loose-box",
    title: "Loose box",
    sample: "A plate annotation includes too much bumper and road.",
    prompt:
      "The class label is correct, but the coordinates teach a blurry boundary. Which training signal takes the hit first?",
    bestAnswer: "box-loss",
    productRisk:
      "The detector may learn imprecise boxes, causing extra blur or poor IoU during evaluation.",
    repair: "Tighten the annotation around the visible private object boundary.",
    memoryCue: "Box regression learns coordinate corrections from the annotation geometry.",
    interviewAnswer:
      "I would treat this as a localization target problem: the model can learn plate, but it is being trained to place the box badly.",
    simulatorLabel: "Load loose-box training view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "class-loss",
        label: "Class label signal",
        signal: "classification loss",
        feedback:
          "The class can still be right. The training target that is visibly bad here is the coordinate target.",
      },
      {
        id: "box-loss",
        label: "Box coordinate signal",
        signal: "localization loss",
        feedback:
          "Correct. The model is learning from a loose coordinate target, so localization quality suffers.",
      },
      {
        id: "background-signal",
        label: "Missing-object signal",
        signal: "background/objectness",
        feedback:
          "A missing-label signal would tell the model no object exists. Here the object exists, but the box is sloppy.",
      },
      {
        id: "split-integrity",
        label: "Split integrity",
        signal: "evaluation leakage",
        feedback:
          "Leakage can fake evaluation quality, but it is not the direct training error in this sample.",
      },
    ],
  },
  {
    id: "missing-label",
    title: "Missing privacy object",
    sample: "A tiny far face is visible, but the annotation file has no face box.",
    prompt:
      "When an object is present but unlabeled, what does the detector learn from that region during training?",
    bestAnswer: "background-signal",
    productRisk:
      "The model can learn to ignore exactly the small-object slice that creates the highest privacy risk.",
    repair: "Add the missing box and audit similar tiny, occluded, and low-resolution faces.",
    memoryCue: "Missing labels can teach the model that a real object is background.",
    interviewAnswer:
      "I would flag this as a dangerous missing-label problem because it creates a false background signal and later shows up as false negatives.",
    simulatorLabel: "Load missing-label risk view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "class-loss",
        label: "Class label signal",
        signal: "classification loss",
        feedback:
          "Wrong class labels corrupt class loss. A missing box is worse: the object may be treated as background.",
      },
      {
        id: "box-loss",
        label: "Box coordinate signal",
        signal: "localization loss",
        feedback:
          "There is no coordinate target if the annotation is missing, so the bigger issue is the background signal.",
      },
      {
        id: "background-signal",
        label: "Missing-object signal",
        signal: "background/objectness",
        feedback:
          "Correct. The detector gets no positive target there and may learn that the private object is background.",
      },
      {
        id: "split-integrity",
        label: "Split integrity",
        signal: "evaluation leakage",
        feedback:
          "The split can still be clean. The direct problem is that the training target says no object exists.",
      },
    ],
  },
  {
    id: "split-leakage",
    title: "Leaky train/test split",
    sample: "Near-duplicate frames from the same street sequence land in both train and test.",
    prompt:
      "The labels may be correct, but the test set is no longer an honest future-data check. What failed?",
    bestAnswer: "split-integrity",
    productRisk:
      "Metrics can look strong while the model is still unproven on new streets, cameras, weather, and geography.",
    repair: "Split by sequence, location, or capture group before measuring validation and test metrics.",
    memoryCue: "Training teaches the model. Evaluation proves whether that learning transfers.",
    interviewAnswer:
      "I would call this evaluation leakage: the model may see almost the same scene during training and testing, so the test metric overstates real-world safety.",
    simulatorLabel: "Load leakage discussion view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "class-loss",
        label: "Class label signal",
        signal: "classification loss",
        feedback:
          "The class labels may be fine. The broken part is whether the evaluation set is independent.",
      },
      {
        id: "box-loss",
        label: "Box coordinate signal",
        signal: "localization loss",
        feedback:
          "The coordinates may be fine. Leakage makes the reported metric untrustworthy.",
      },
      {
        id: "background-signal",
        label: "Missing-object signal",
        signal: "background/objectness",
        feedback:
          "Missing labels hurt objectness and recall. This case is about near-duplicate evaluation data.",
      },
      {
        id: "split-integrity",
        label: "Split integrity",
        signal: "validation/test leakage",
        feedback:
          "Correct. The test set no longer proves transfer because it contains near-duplicates of training scenes.",
      },
    ],
  },
];

const trainingLoopScenarios: TrainingLoopScenario[] = [
  {
    id: "underfit",
    title: "Model is not learning enough",
    pattern: "Train loss high, validation loss high, recall still weak.",
    prompt:
      "Both train and validation loss are still high after a short run. What should you try before blaming overfitting?",
    bestAction: "continue-training",
    diagnosis:
      "This looks like underfitting or an unfinished learning run: the model has not fit the training examples yet.",
    repair:
      "Continue training after checking learning rate, batch quality, labels, and whether the model has enough capacity.",
    interviewAnswer:
      "I would not jump to regularization. If train and validation loss are both high, I first check whether the detector is learning at all, then train longer or adjust capacity/learning rate.",
    simulatorLabel: "Load underfit training view",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    curve: [
      { epoch: 1, trainLoss: 0.92, valLoss: 0.95, sliceRecall: 0.25 },
      { epoch: 2, trainLoss: 0.84, valLoss: 0.89, sliceRecall: 0.35 },
      { epoch: 3, trainLoss: 0.78, valLoss: 0.82, sliceRecall: 0.45 },
      { epoch: 4, trainLoss: 0.72, valLoss: 0.77, sliceRecall: 0.5 },
    ],
    choices: [
      {
        id: "continue-training",
        label: "Continue and debug learning",
        cue: "underfit response",
        feedback:
          "Correct. Both losses are high, so the model has not learned enough before you worry about overfitting.",
      },
      {
        id: "regularize",
        label: "Add regularization first",
        cue: "overfit response",
        feedback:
          "Regularization helps when train loss is low but validation gets worse. That is not this pattern.",
      },
      {
        id: "stop-best",
        label: "Stop at the best epoch",
        cue: "early-stop response",
        feedback:
          "Early stopping needs a validation curve that has already turned around. Here both curves are still improving.",
      },
      {
        id: "targeted-data",
        label: "Collect only hard-slice data",
        cue: "slice response",
        feedback:
          "Hard-slice data may help later, but first confirm the base detector can learn the training set.",
      },
    ],
  },
  {
    id: "overfit",
    title: "Model memorizes training scenes",
    pattern: "Train loss keeps falling while validation loss rises.",
    prompt:
      "The detector is getting better on training frames but worse on validation streets. What is the strongest first diagnosis?",
    bestAction: "regularize",
    diagnosis:
      "This is overfitting: the model is learning the training scenes better than it generalizes to held-out streets.",
    repair:
      "Use more diverse data, augmentation, regularization, simpler heads, or choose the checkpoint with better validation behavior.",
    interviewAnswer:
      "I would call out overfitting because train loss improves while validation loss degrades. For the blurring system, that means privacy safety may not transfer to new streets.",
    simulatorLabel: "Load overfit validation view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    curve: [
      { epoch: 1, trainLoss: 0.68, valLoss: 0.7, sliceRecall: 0.64 },
      { epoch: 2, trainLoss: 0.46, valLoss: 0.55, sliceRecall: 0.72 },
      { epoch: 3, trainLoss: 0.31, valLoss: 0.62, sliceRecall: 0.68 },
      { epoch: 4, trainLoss: 0.2, valLoss: 0.75, sliceRecall: 0.61 },
    ],
    choices: [
      {
        id: "continue-training",
        label: "Train longer",
        cue: "more epochs",
        feedback:
          "That usually worsens this pattern. The model is already fitting training data while validation degrades.",
      },
      {
        id: "regularize",
        label: "Improve generalization",
        cue: "overfit response",
        feedback:
          "Correct. The train/validation gap says the model is memorizing training scenes instead of transferring.",
      },
      {
        id: "stop-best",
        label: "Ignore validation and ship",
        cue: "bad release",
        feedback:
          "Shipping from training loss alone is risky. The validation set is warning you about new-street behavior.",
      },
      {
        id: "targeted-data",
        label: "Only lower threshold",
        cue: "threshold patch",
        feedback:
          "Thresholding can change operating points, but it does not fix the underlying generalization gap.",
      },
    ],
  },
  {
    id: "early-stop",
    title: "Best checkpoint happened earlier",
    pattern: "Validation improves, then turns worse while training keeps improving.",
    prompt:
      "Validation loss bottoms out at epoch 3, then worsens. Which checkpoint should become your candidate for evaluation?",
    bestAction: "stop-best",
    diagnosis:
      "The useful model is the checkpoint that performed best on validation, not necessarily the last epoch.",
    repair:
      "Use early stopping or checkpoint selection, then evaluate that candidate on the untouched test set and hard slices.",
    interviewAnswer:
      "I would select the best validation checkpoint and keep the test set untouched. The last epoch can be worse even if training loss keeps improving.",
    simulatorLabel: "Load best-checkpoint view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    curve: [
      { epoch: 1, trainLoss: 0.78, valLoss: 0.82, sliceRecall: 0.45 },
      { epoch: 2, trainLoss: 0.52, valLoss: 0.58, sliceRecall: 0.68 },
      { epoch: 3, trainLoss: 0.38, valLoss: 0.44, sliceRecall: 0.81 },
      { epoch: 4, trainLoss: 0.28, valLoss: 0.51, sliceRecall: 0.76 },
    ],
    choices: [
      {
        id: "continue-training",
        label: "Always use the last epoch",
        cue: "last checkpoint",
        feedback:
          "The last epoch has lower train loss, but validation has already worsened. That is not the safest candidate.",
      },
      {
        id: "regularize",
        label: "Change architecture immediately",
        cue: "too early",
        feedback:
          "You may tune later, but first select the checkpoint that already validated best.",
      },
      {
        id: "stop-best",
        label: "Keep the best validation checkpoint",
        cue: "early stop",
        feedback:
          "Correct. Validation chooses the candidate; the untouched test set gives the final estimate.",
      },
      {
        id: "targeted-data",
        label: "Collect more reports first",
        cue: "feedback data",
        feedback:
          "Reports are useful, but this curve already tells you which checkpoint to evaluate next.",
      },
    ],
  },
  {
    id: "slice-gap",
    title: "Average metric hides tiny-face risk",
    pattern: "Overall validation looks okay, but tiny-face recall remains low.",
    prompt:
      "The average validation curve looks acceptable, but tiny distant faces still have poor recall. What should drive the next training loop?",
    bestAction: "targeted-data",
    diagnosis:
      "The aggregate metric is hiding a hard-slice failure. The model is not safe enough on the privacy cases that matter.",
    repair:
      "Add targeted tiny-face and angled-plate examples, audit labels, tune sampling or loss weighting, and evaluate the slice separately.",
    interviewAnswer:
      "I would not trust the average metric alone. I would build a hard-slice training and evaluation loop for tiny faces because that is where privacy risk remains.",
    simulatorLabel: "Load hard-slice training view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    curve: [
      { epoch: 1, trainLoss: 0.62, valLoss: 0.66, sliceRecall: 0.3 },
      { epoch: 2, trainLoss: 0.48, valLoss: 0.52, sliceRecall: 0.38 },
      { epoch: 3, trainLoss: 0.39, valLoss: 0.46, sliceRecall: 0.42 },
      { epoch: 4, trainLoss: 0.34, valLoss: 0.43, sliceRecall: 0.44 },
    ],
    choices: [
      {
        id: "continue-training",
        label: "Keep optimizing average loss",
        cue: "average only",
        feedback:
          "The average is already hiding the problem. More generic training may not fix the risky slice.",
      },
      {
        id: "regularize",
        label: "Regularize the whole model",
        cue: "generalization",
        feedback:
          "Regularization may help overfitting, but the key evidence here is a specific privacy slice gap.",
      },
      {
        id: "stop-best",
        label: "Stop because average val is fine",
        cue: "unsafe stop",
        feedback:
          "For this product, average validation is not enough if tiny faces are still missed.",
      },
      {
        id: "targeted-data",
        label: "Run a hard-slice training loop",
        cue: "slice response",
        feedback:
          "Correct. The next loop should target the failure slice and prove recall there, not only average loss.",
      },
    ],
  },
];

const metricScenarios: MetricScenario[] = [
  {
    id: "iou-gate",
    title: "IoU decides whether a box counts",
    concept: "Localization quality",
    prompt:
      "A predicted face box overlaps the true face by IoU 0.42. The evaluation rule is IoU >= 0.50. How should this prediction be counted?",
    bestChoice: "count-fn-fp",
    memoryCue:
      "IoU is the location gate. A box can have the right class and still fail if it does not cover the object well enough.",
    interviewAnswer:
      "I would count it as a localization failure: below the IoU threshold, the face is still effectively missed, and the loose prediction may also count as a false positive.",
    simulatorLabel: "Load IoU gate view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    evidence: [
      {
        label: "Loose face box",
        metric: "IoU 0.42",
        meaning: "Below a 0.50 match gate.",
      },
      {
        label: "Good face box",
        metric: "IoU 0.68",
        meaning: "Passes 0.50, may fail stricter 0.75.",
      },
      {
        label: "Tight plate box",
        metric: "IoU 0.82",
        meaning: "Strong localization.",
      },
    ],
    choices: [
      {
        id: "count-tp",
        label: "Count it as a true positive",
        cue: "class is right",
        feedback:
          "Not enough. Detection evaluation needs class and location; below the IoU gate, the localization did not pass.",
      },
      {
        id: "count-fn-fp",
        label: "Treat it as a miss plus bad prediction",
        cue: "IoU gate failed",
        feedback:
          "Correct. The true face is not matched, and the loose prediction can count as a false positive.",
      },
      {
        id: "ignore-location",
        label: "Ignore IoU for privacy",
        cue: "unsafe shortcut",
        feedback:
          "That hides localization failures. The blur renderer needs the right pixels, not only the right label.",
      },
    ],
  },
  {
    id: "confidence-threshold",
    title: "Threshold chooses the operating point",
    concept: "Precision-recall tradeoff",
    prompt:
      "For privacy blurring, which operating point should you inspect first when the current model is missing tiny faces?",
    bestChoice: "recall-first",
    memoryCue:
      "Confidence threshold is a product knob: raise it for cleaner predictions, lower it to recover weak detections.",
    interviewAnswer:
      "I would inspect a recall-first operating point, then measure the false positives it introduces. For privacy, a false negative is usually more dangerous than extra blur.",
    simulatorLabel: "Load recall-first metric view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.45,
      iouThreshold: 0.45,
      showTruth: true,
    },
    evidence: [
      {
        label: "Strict threshold",
        metric: "P 100% / R 75%",
        meaning: "Clean boxes, but a private object is missed.",
      },
      {
        label: "Balanced threshold",
        metric: "P 80% / R 100%",
        meaning: "Full recall with some extra blur.",
      },
      {
        label: "Recall-first threshold",
        metric: "P 67% / R 100%",
        meaning: "More review noise, fewer privacy misses.",
      },
    ],
    choices: [
      {
        id: "precision-only",
        label: "Maximize precision first",
        cue: "clean output",
        feedback:
          "Precision matters, but if tiny faces are missed, a clean output can still be unsafe.",
      },
      {
        id: "recall-first",
        label: "Inspect recall-first behavior",
        cue: "privacy miss cost",
        feedback:
          "Correct. Start from privacy risk, then manage the extra false positives with QA and thresholding.",
      },
      {
        id: "accuracy-only",
        label: "Use image accuracy",
        cue: "wrong metric",
        feedback:
          "Image accuracy does not tell you which private pixels were found or missed.",
      },
    ],
  },
  {
    id: "pr-curve",
    title: "PR curve shows the whole tradeoff",
    concept: "Curve, not one number",
    prompt:
      "Two detectors tie at one threshold, but one keeps better recall as you sweep thresholds. What does the PR curve add?",
    bestChoice: "curve-quality",
    memoryCue:
      "A single threshold is one operating point. A PR curve shows how precision and recall move across many thresholds.",
    interviewAnswer:
      "I would compare the precision-recall curve because deployment can choose different thresholds later. The curve shows whether the detector ranks real privacy objects above noise.",
    simulatorLabel: "Load threshold sweep metric view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: true,
    },
    evidence: [
      {
        label: "0.70 threshold",
        metric: "High P, lower R",
        meaning: "Strict operating point.",
      },
      {
        label: "0.50 threshold",
        metric: "Balanced P/R",
        meaning: "Middle operating point.",
      },
      {
        label: "0.35 threshold",
        metric: "Lower P, higher R",
        meaning: "Recall-heavy operating point.",
      },
    ],
    choices: [
      {
        id: "one-threshold",
        label: "Only compare the shipped threshold",
        cue: "one point",
        feedback:
          "The shipped threshold matters, but it can hide whether the detector ranks good boxes above noisy boxes.",
      },
      {
        id: "curve-quality",
        label: "Compare ranking across thresholds",
        cue: "PR curve",
        feedback:
          "Correct. The curve tells you whether the model remains useful as the product changes the threshold.",
      },
      {
        id: "skip-slices",
        label: "Skip hard-slice metrics",
        cue: "average trap",
        feedback:
          "The curve is useful, but you still need slice curves for tiny faces, night plates, and occlusions.",
      },
    ],
  },
  {
    id: "map-ranking",
    title: "mAP is not plain accuracy",
    concept: "Detection ranking quality",
    prompt:
      "An interviewer asks why you would report mAP instead of just image accuracy. What is the strongest answer?",
    bestChoice: "map-detection",
    memoryCue:
      "Accuracy says whether an image-level answer was right. Detection metrics score boxes, classes, confidence ranking, and IoU gates.",
    interviewAnswer:
      "I would report mAP because detection has to rank many boxes with classes and localization quality. Then I would add recall and slice metrics for the privacy cases we cannot miss.",
    simulatorLabel: "Load mAP discussion view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    evidence: [
      {
        label: "Image accuracy",
        metric: "private object present?",
        meaning: "Does not locate pixels to blur.",
      },
      {
        label: "Precision / recall",
        metric: "TP, FP, FN boxes",
        meaning: "Scores one operating point.",
      },
      {
        label: "mAP",
        metric: "area across PR curve",
        meaning: "Summarizes ranking quality across thresholds and classes.",
      },
    ],
    choices: [
      {
        id: "accuracy-enough",
        label: "Accuracy is enough",
        cue: "classification habit",
        feedback:
          "That is the classification reflex. The blur system needs where, not only whether.",
      },
      {
        id: "map-detection",
        label: "mAP scores ranked boxes",
        cue: "detection metric",
        feedback:
          "Correct. mAP reflects box ranking across thresholds; privacy still needs recall and slice analysis too.",
      },
      {
        id: "map-replaces-recall",
        label: "mAP replaces recall",
        cue: "incomplete",
        feedback:
          "mAP is useful, but a privacy system still needs explicit false-negative and hard-slice recall checks.",
      },
    ],
  },
];

const evaluationScenarios: EvaluationScenario[] = [
  {
    id: "recover-recall",
    title: "Recover the missed far face",
    mode: "one-stage",
    prompt:
      "The one-stage detector is fast, but the tiny far face is missed at a strict confidence threshold. What threshold policy should you try first?",
    goal: "Reach zero false negatives, even if one false positive appears.",
    bestChoice: "recall",
    simulatorLabel: "Load recall recovery view",
    memoryCue:
      "Lowering the threshold usually increases recall. In privacy systems, that can be worth extra blur.",
    interviewAnswer:
      "I would lower the threshold, inspect false positives, and verify recall on the small-object slice before shipping.",
    options: [
      {
        id: "strict",
        label: "Strict threshold",
        threshold: 0.7,
        iouThreshold: 0.45,
        note: "High confidence only. Usually clean, but can miss small objects.",
      },
      {
        id: "balanced",
        label: "Balanced threshold",
        threshold: 0.5,
        iouThreshold: 0.45,
        note: "Middle ground. Often good, but may still miss weak privacy detections.",
      },
      {
        id: "recall",
        label: "Recall-first threshold",
        threshold: 0.45,
        iouThreshold: 0.45,
        note: "Includes weaker boxes to reduce false negatives.",
      },
    ],
  },
  {
    id: "clean-preview",
    title: "Keep the live preview clean",
    mode: "one-stage",
    prompt:
      "The preview UI must feel fast and should avoid obvious over-blurring while a slower offline pass will run later.",
    goal: "Keep false positives low in the first-pass preview.",
    bestChoice: "strict",
    simulatorLabel: "Load clean preview eval",
    memoryCue:
      "Precision asks how many predicted blur boxes were actually private objects. It is useful, but never enough by itself.",
    interviewAnswer:
      "For a preview pass, I can use a stricter threshold if a later safety pass is responsible for hard recall.",
    options: [
      {
        id: "strict",
        label: "Strict threshold",
        threshold: 0.7,
        iouThreshold: 0.45,
        note: "Removes the sign-like false positive, but misses the far face.",
      },
      {
        id: "balanced",
        label: "Balanced threshold",
        threshold: 0.5,
        iouThreshold: 0.45,
        note: "Lets more boxes through, including a sign-like false positive.",
      },
      {
        id: "recall",
        label: "Recall-first threshold",
        threshold: 0.45,
        iouThreshold: 0.45,
        note: "Best for privacy coverage, but less clean for preview UI.",
      },
    ],
  },
  {
    id: "audit-slices",
    title: "Audit hard privacy slices",
    mode: "two-stage",
    prompt:
      "A privacy audit is focused on tiny faces and angled plates. You need strong recall without adding unnecessary review noise.",
    goal: "Get full recall while keeping the detector reasonably clean.",
    bestChoice: "balanced",
    simulatorLabel: "Load slice audit eval",
    memoryCue:
      "Slice analysis asks where the model fails: distance, angle, night, occlusion, geography, or image quality.",
    interviewAnswer:
      "I would evaluate the candidate on the blocked slices and choose the threshold that preserves recall without avoidable false positives.",
    options: [
      {
        id: "strict",
        label: "Strict threshold",
        threshold: 0.75,
        iouThreshold: 0.45,
        note: "Can miss the far face because its confidence is just below the cutoff.",
      },
      {
        id: "balanced",
        label: "Balanced threshold",
        threshold: 0.58,
        iouThreshold: 0.45,
        note: "Keeps the far face and avoids the low-score window false positive.",
      },
      {
        id: "recall",
        label: "Recall-first threshold",
        threshold: 0.35,
        iouThreshold: 0.45,
        note: "Keeps recall, but admits extra low-score review noise.",
      },
    ],
  },
  {
    id: "threshold-sweep",
    title: "Explain a threshold sweep",
    mode: "one-stage",
    prompt:
      "An interviewer asks why one metric number is not enough. Pick the threshold setting that best demonstrates the precision-recall tradeoff.",
    goal: "Show that recall can improve when you accept more candidate boxes.",
    bestChoice: "recall",
    simulatorLabel: "Load threshold sweep view",
    memoryCue:
      "mAP summarizes ranking quality across thresholds; a single threshold is one operating point on that curve.",
    interviewAnswer:
      "I would describe precision and recall across thresholds, then use mAP and slice metrics to compare model ranking quality.",
    options: [
      {
        id: "strict",
        label: "Strict threshold",
        threshold: 0.7,
        iouThreshold: 0.45,
        note: "Clean operating point, but hides the recall tradeoff.",
      },
      {
        id: "balanced",
        label: "Balanced threshold",
        threshold: 0.5,
        iouThreshold: 0.45,
        note: "Shows some added noise but still misses a weak object.",
      },
      {
        id: "recall",
        label: "Recall-first threshold",
        threshold: 0.45,
        iouThreshold: 0.45,
        note: "Makes the tradeoff visible: recall improves while precision can drop.",
      },
    ],
  },
];

const feedbackLoopScenarios: FeedbackLoopScenario[] = [
  {
    id: "missed-tiny-face",
    title: "Turn a miss into a hard slice",
    stage: "False negative",
    prompt:
      "A tiny far-away face was missed in production. What is the strongest next ML action?",
    productSignal: "A missed face is a privacy failure, not just a lower score.",
    bestAction: "slice-data",
    simulatorLabel: "Load reported miss view",
    simulatorSettings: {
      step: "blur",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
      reportedIds: ["report-face-far"],
    },
    memoryCue:
      "False negatives should become named hard slices, not vague complaints.",
    interviewAnswer:
      "I would reproduce the miss, label similar tiny-face examples, retrain or tune on that hard slice, and block release until slice recall improves.",
    loopPlan: [
      "Reproduce the missed object with ground truth visible.",
      "Label similar tiny, far, occluded, and low-quality faces.",
      "Retrain or tune the detector against that named slice.",
      "Gate the next release on slice recall, not only average mAP.",
    ],
    evidence: [
      {
        label: "Failure type",
        value: "FN: far face",
        meaning: "The object exists, but the model did not protect it.",
      },
      {
        label: "Likely cause",
        value: "small-object confidence",
        meaning: "The detector ranks the tiny face below the strict threshold.",
      },
      {
        label: "Metric to watch",
        value: "slice recall",
        meaning: "Average recall can hide this exact privacy risk.",
      },
    ],
    choices: [
      {
        id: "threshold-only",
        label: "Only lower the threshold globally",
        cue: "quick patch",
        feedback:
          "A lower threshold may help, but without a named slice you cannot prove the miss is fixed or avoid extra noise.",
      },
      {
        id: "slice-data",
        label: "Create a tiny-face hard slice and retrain/tune against it",
        cue: "data loop",
        feedback:
          "Correct. The report becomes a reproducible slice, then the slice becomes a training and release gate.",
      },
      {
        id: "ship-average",
        label: "Ignore it if overall mAP is still high",
        cue: "average trap",
        feedback:
          "This is the dangerous average-metric trap. Privacy failures often live in small slices.",
      },
    ],
  },
  {
    id: "shop-sign-false-positive",
    title: "Reduce a recurring false positive",
    stage: "False positive",
    prompt:
      "A rectangular shop sign is repeatedly detected as a license plate. What is the best improvement loop?",
    productSignal:
      "Extra blur is less risky than a miss, but recurring false positives still hurt product quality.",
    bestAction: "negative-mining",
    simulatorLabel: "Load false-positive view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue:
      "False positives often need hard negatives: examples that look tempting but should be background.",
    interviewAnswer:
      "I would collect hard negative signs, audit labels, retrain with those negatives, and verify precision without sacrificing privacy recall.",
    loopPlan: [
      "Cluster repeated false positives by visual pattern.",
      "Add labeled hard negatives such as signs, windows, and decals.",
      "Retrain or calibrate while preserving recall on real plates.",
      "Check precision and recall together before changing production thresholds.",
    ],
    evidence: [
      {
        label: "Failure type",
        value: "FP: sign",
        meaning: "The model proposes blur where no private plate exists.",
      },
      {
        label: "Likely cause",
        value: "plate-like rectangle",
        meaning: "The detector learned shape cues without enough negative contrast.",
      },
      {
        label: "Metric to watch",
        value: "precision + recall",
        meaning: "Clean it up without creating new missed plates.",
      },
    ],
    choices: [
      {
        id: "threshold-only",
        label: "Raise the threshold until the sign disappears",
        cue: "precision patch",
        feedback:
          "That can clean the sign, but it may also remove weak real plates or faces. It needs recall checks.",
      },
      {
        id: "negative-mining",
        label: "Mine hard negatives and verify recall stays safe",
        cue: "hard negatives",
        feedback:
          "Correct. The model needs examples of plate-like background so it learns a sharper boundary.",
      },
      {
        id: "ship-average",
        label: "Treat all false positives as harmless",
        cue: "quality debt",
        feedback:
          "False positives are usually safer than misses, but repeated noisy blur still damages the product.",
      },
    ],
  },
  {
    id: "slice-regression",
    title: "Stop an average-metric regression",
    stage: "Release gate",
    prompt:
      "A retrained model improves overall mAP, but angled license-plate recall drops. What should happen before release?",
    productSignal:
      "A better average can still be a worse privacy product if a critical slice regresses.",
    bestAction: "release-gate",
    simulatorLabel: "Load slice regression view",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.75,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue:
      "Release gates protect the slices the product cannot afford to forget.",
    interviewAnswer:
      "I would block or roll back the release, inspect the angled-plate slice, add targeted data if needed, and require the slice metric to recover before shipping.",
    loopPlan: [
      "Compare candidate and baseline on every critical slice.",
      "Block release when a privacy slice regresses.",
      "Diagnose whether the cause is data, threshold, architecture, or calibration.",
      "Ship only after the slice passes the release gate.",
    ],
    evidence: [
      {
        label: "Overall metric",
        value: "mAP up",
        meaning: "The model ranks boxes better on average.",
      },
      {
        label: "Slice metric",
        value: "angled-plate recall down",
        meaning: "The product risk got worse where it matters.",
      },
      {
        label: "Decision",
        value: "gate release",
        meaning: "Averages cannot overrule critical privacy slices.",
      },
    ],
    choices: [
      {
        id: "ship-average",
        label: "Ship because overall mAP improved",
        cue: "average trap",
        feedback:
          "Not enough. A critical privacy slice can veto a release even when the average improves.",
      },
      {
        id: "release-gate",
        label: "Block release until angled-plate recall recovers",
        cue: "slice gate",
        feedback:
          "Correct. Release criteria should include must-pass slices, not only aggregate metrics.",
      },
      {
        id: "threshold-only",
        label: "Change the threshold without comparing slices",
        cue: "blind tuning",
        feedback:
          "Thresholds must be tested against the same slice matrix, or the fix may move the failure elsewhere.",
      },
    ],
  },
  {
    id: "report-to-retrain",
    title: "Convert reports into the next dataset",
    stage: "Production feedback",
    prompt:
      "Users report missed faces and plates after launch. What makes those reports useful for the next model?",
    productSignal:
      "A report fixes one image only after review, but a labeled report cluster can improve the detector.",
    bestAction: "report-label-retrain",
    simulatorLabel: "Load report correction loop",
    simulatorSettings: {
      step: "blur",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      blurMethod: "pixelate",
      showTruth: true,
      reportedIds: ["report-face-far", "report-plate-left"],
    },
    memoryCue:
      "Reports are raw evidence. They become ML signal only after triage, labels, and evaluation gates.",
    interviewAnswer:
      "I would triage reports, deduplicate clusters, label verified misses, add them to hard slices, retrain, and monitor whether future reports for that slice decrease.",
    loopPlan: [
      "Triage reports into verified miss, false positive, duplicate, or unclear.",
      "Label verified misses with boxes and classes.",
      "Add clustered failures to training and evaluation slices.",
      "Monitor report rate after release to confirm the loop worked.",
    ],
    evidence: [
      {
        label: "Raw signal",
        value: "user reports",
        meaning: "Useful but noisy evidence from production.",
      },
      {
        label: "ML conversion",
        value: "verified labels",
        meaning: "The report must become supervised training signal.",
      },
      {
        label: "Long-term proof",
        value: "report rate down",
        meaning: "The fix should reduce similar future failures.",
      },
    ],
    choices: [
      {
        id: "report-label-retrain",
        label: "Triage, label, slice, retrain, and monitor",
        cue: "closed loop",
        feedback:
          "Correct. That turns production pain into a measurable training and evaluation loop.",
      },
      {
        id: "threshold-only",
        label: "Only add manual blur boxes forever",
        cue: "manual patch",
        feedback:
          "Manual correction protects individual images, but it does not teach the next model.",
      },
      {
        id: "ship-average",
        label: "Ignore low-volume reports",
        cue: "silent risk",
        feedback:
          "Low volume can still reveal a high-severity slice. Triage first, then decide priority.",
      },
    ],
  },
];

const capstoneScenarios: CapstoneScenario[] = [
  {
    id: "interview-story",
    title: "Tell the 90-second project story",
    stage: "Interview opening",
    prompt:
      "An interviewer says: 'Walk me through your blurring system project.' What is the strongest opening structure?",
    bestChoice: "output-first",
    simulatorLabel: "Load end-to-end detector view",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue:
      "Start from the product output, not from model jargon. Then explain why the ML category follows.",
    interviewAnswer:
      "The project protects privacy by finding faces and license plates before display. Because the renderer needs class labels and box coordinates, I framed it as object detection, then built the pipeline from data labels to detector outputs, NMS, blur, evaluation, and feedback reports.",
    portfolioArtifact:
      "README opening should show the product goal, output shape, app screenshot, and the learning spine.",
    answerShape: [
      "Product goal: protect faces and plates.",
      "ML category: object detection because output is what plus where.",
      "Pipeline: image, detector, threshold, NMS, blur.",
      "Learning proof: data, model selection, evaluation, and feedback loop.",
    ],
    choices: [
      {
        id: "output-first",
        label: "Start with privacy goal, output shape, then the lifecycle pipeline.",
        cue: "product first",
        feedback:
          "Correct. This makes the project sound like applied ML, not a disconnected architecture list.",
      },
      {
        id: "model-first",
        label: "Start by naming CNNs, RPNs, YOLO, and mAP before the product goal.",
        cue: "jargon first",
        feedback:
          "Those concepts matter, but the strongest answer first explains what the product needed the model to output.",
      },
      {
        id: "demo-only",
        label: "Only say that you built a React demo with buttons and canvas boxes.",
        cue: "implementation only",
        feedback:
          "The demo matters, but the interview story should connect the prototype to ML decisions.",
      },
    ],
  },
  {
    id: "architecture-walkthrough",
    title: "Explain the architecture without hand-waving",
    stage: "Model walkthrough",
    prompt:
      "You need to explain how a detector turns pixels into blur-ready boxes. Which answer is strongest?",
    bestChoice: "pipeline-linked",
    simulatorLabel: "Load architecture walkthrough",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: false,
    },
    memoryCue:
      "Architecture is a chain of responsibilities: features, proposals or dense heads, scores, boxes, cleanup.",
    interviewAnswer:
      "I would describe convolutional features first, then the detection head. In two-stage detection, an RPN proposes candidate regions before a classifier/refiner labels and adjusts boxes. In one-stage detection, a dense head predicts boxes and classes directly. Thresholding and NMS turn many raw boxes into the final blur targets.",
    portfolioArtifact:
      "Architecture section should include the one-stage and two-stage chains plus a note on why NMS exists.",
    answerShape: [
      "Backbone: convolutional features preserve spatial evidence.",
      "Detector head: predicts classes, scores, and box offsets.",
      "Two-stage vs one-stage: proposal-first recall vs direct speed.",
      "Post-processing: threshold and NMS produce blur-ready boxes.",
    ],
    choices: [
      {
        id: "pipeline-linked",
        label: "Explain each stage by the responsibility it has in the blur pipeline.",
        cue: "responsibility chain",
        feedback:
          "Correct. You are explaining the system, not reciting architecture vocabulary.",
      },
      {
        id: "tools-list",
        label: "List every architecture name you know without tying them to boxes or blur.",
        cue: "name dropping",
        feedback:
          "Architecture names are less useful than explaining how predictions become product actions.",
      },
      {
        id: "accuracy-only",
        label: "Say the architecture is done once it predicts whether the image contains a face.",
        cue: "classification trap",
        feedback:
          "That falls back to classification. The system needs localized boxes for the renderer.",
      },
    ],
  },
  {
    id: "evaluation-defense",
    title: "Defend the evaluation strategy",
    stage: "Evaluation defense",
    prompt:
      "The interviewer asks why you did not just maximize accuracy. What is the best answer?",
    bestChoice: "risk-metrics",
    simulatorLabel: "Load evaluation defense view",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    memoryCue:
      "Evaluation starts with risk: false negatives expose people, false positives usually blur harmless pixels.",
    interviewAnswer:
      "Accuracy is not enough because detection quality depends on boxes, classes, confidence, and localization. I would report IoU matching, precision, recall, mAP, latency, and hard-slice recall, with false negatives treated as the highest privacy risk.",
    portfolioArtifact:
      "Evaluation section should show TP/FP/FN, precision/recall, missed-object examples, and the threshold tradeoff.",
    answerShape: [
      "Reject plain accuracy because localization matters.",
      "Define TP, FP, FN through IoU-matched boxes.",
      "Explain recall-first privacy risk and precision tradeoffs.",
      "Add slices, latency, and production reports.",
    ],
    choices: [
      {
        id: "risk-metrics",
        label: "Use detection metrics and explain the false-negative privacy risk.",
        cue: "risk-backed metrics",
        feedback:
          "Correct. The metrics are credible because they answer the product risk.",
      },
      {
        id: "accuracy-only",
        label: "Use image-level accuracy because it is a familiar metric.",
        cue: "wrong metric",
        feedback:
          "Image accuracy does not prove the right pixels are blurred.",
      },
      {
        id: "model-first",
        label: "Pick the largest model and assume evaluation will be good enough.",
        cue: "model-size trap",
        feedback:
          "Model size does not replace evaluation. You still need slice evidence and error analysis.",
      },
    ],
  },
  {
    id: "portfolio-review",
    title: "Make the GitHub project prove learning",
    stage: "Portfolio review",
    prompt:
      "Someone reviews your GitHub repo for interview signal. What should the project prove?",
    bestChoice: "portfolio-evidence",
    simulatorLabel: "Load portfolio-ready view",
    simulatorSettings: {
      step: "blur",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      blurMethod: "pixelate",
      showTruth: true,
      reportedIds: ["report-face-far", "report-plate-left"],
    },
    memoryCue:
      "A portfolio project should prove decisions, tradeoffs, and learning, not just that the UI runs.",
    interviewAnswer:
      "I would make the repo show the product problem, ML framing, data assumptions, model tradeoffs, evaluation metrics, failure analysis, and a demo that lets reviewers reproduce those decisions. The learning records explain what I learned and how I would improve the next version.",
    portfolioArtifact:
      "GitHub should include a demo GIF or screenshot, concept map, learning records, known limitations, and next experiments.",
    answerShape: [
      "Demo: reviewer can interact with the system.",
      "README: explains ML decisions and tradeoffs.",
      "Learning records: prove concept growth over time.",
      "Limitations: honestly separate prototype from production model.",
    ],
    choices: [
      {
        id: "portfolio-evidence",
        label: "Show the demo, ML reasoning, learning records, limitations, and next experiments.",
        cue: "evidence package",
        feedback:
          "Correct. A good portfolio repo makes your thinking reviewable, not only your UI.",
      },
      {
        id: "demo-only",
        label: "Only publish the demo and let reviewers infer the ML concepts.",
        cue: "too implicit",
        feedback:
          "Reviewers may not infer your learning. Make the reasoning visible in the README and records.",
      },
      {
        id: "tools-list",
        label: "Emphasize tool names more than model choices, metrics, and tradeoffs.",
        cue: "tool bias",
        feedback:
          "Tools are useful, but the interview signal is your ML judgment and ability to explain decisions.",
      },
    ],
  },
];

const recallPrompts: RecallPrompt[] = [
  {
    id: "category-output",
    stage: "ML category",
    title: "Detection, not classification",
    interviewerPrompt:
      "An interviewer asks why this blurring system is an object-detection problem instead of plain image classification.",
    answerShape: [
      "Name the required output shape.",
      "Connect class labels to box coordinates.",
      "Tie the box to the blur renderer.",
    ],
    memoryCue:
      "Classification answers what is present. Detection answers what and where, which is what the renderer needs.",
    durableMemory:
      "If the product must act on pixels, the model output must include location.",
    transferPrompt:
      "Transfer it: explain why detecting damaged packages in warehouse photos is not just image classification.",
    masteryChecks: [
      "I can state the output shape without looking.",
      "I can explain why classification is insufficient.",
      "I can connect the prediction to a product action.",
    ],
    simulatorLabel: "Load category recall view",
    topicId: "category",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "boxes",
        label: "Because the system must output face/plate classes plus bounding boxes for where to blur.",
        correct: true,
        feedback:
          "Correct. The product action depends on localized boxes, not a single image-level label.",
      },
      {
        id: "binary",
        label: "Because the model only needs to say whether an image contains any private object.",
        correct: false,
        feedback:
          "That is classification. It would not tell the renderer which pixels need protection.",
      },
      {
        id: "speed",
        label: "Because object detection is always faster than classification.",
        correct: false,
        feedback:
          "Speed is not the reason. The output contract is the reason: class plus location.",
      },
    ],
  },
  {
    id: "data-missing-label",
    stage: "Data preparation",
    title: "The silent recall killer",
    interviewerPrompt:
      "You inspect labels and find that tiny far-away faces are sometimes unlabeled. What failure does that create?",
    answerShape: [
      "Identify the label defect.",
      "Explain the training signal it creates.",
      "Connect it to false negatives.",
    ],
    memoryCue:
      "A missed annotation teaches the detector that a real private object can be treated like background.",
    durableMemory:
      "Label quality sets the ceiling for recall because the model learns from what annotators mark as real.",
    transferPrompt:
      "Transfer it: explain what happens if a medical dataset leaves small tumors unlabeled.",
    masteryChecks: [
      "I can name the annotation failure.",
      "I can explain the wrong training signal.",
      "I can connect it to false negatives at evaluation time.",
    ],
    simulatorLabel: "Load data recall view",
    topicId: "data",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "missing-background",
        label: "The model may learn that small real faces are background, increasing false negatives.",
        correct: true,
        feedback:
          "Correct. Missing labels poison recall because the model is not rewarded for detecting those objects.",
      },
      {
        id: "higher-precision",
        label: "The model becomes safer because it sees fewer uncertain examples.",
        correct: false,
        feedback:
          "Fewer labels do not make a privacy detector safer. They hide the exact cases it must learn.",
      },
      {
        id: "only-format",
        label: "It only changes COCO/Pascal/YOLO formatting, not model behavior.",
        correct: false,
        feedback:
          "Coordinate format is separate. Missing annotations change the learning target itself.",
      },
    ],
  },
  {
    id: "conv-features",
    stage: "Model development",
    title: "Why convolutional layers matter",
    interviewerPrompt:
      "Explain what convolutional layers contribute before a detector head predicts faces and plates.",
    answerShape: [
      "Start with local visual patterns.",
      "Build toward spatial feature maps.",
      "Explain why location is preserved.",
    ],
    memoryCue:
      "Convolutions scan local patterns and keep spatial layout, so later heads can predict where objects are.",
    durableMemory:
      "Convolutional backbones convert pixels into spatial evidence that detection heads can localize.",
    transferPrompt:
      "Transfer it: explain why OCR models need spatial visual features before reading text boxes.",
    masteryChecks: [
      "I can explain early vs deeper visual features.",
      "I can say why spatial layout matters.",
      "I can separate backbone work from NMS work.",
    ],
    simulatorLabel: "Load model recall view",
    topicId: "model-dev",
    simulatorSettings: {
      step: "detector",
      mode: "one-stage",
      confidenceThreshold: 0.5,
      iouThreshold: 0.45,
      showTruth: false,
    },
    choices: [
      {
        id: "spatial-features",
        label: "They turn pixels into spatial feature maps that detector heads use for classes and box offsets.",
        correct: true,
        feedback:
          "Correct. The backbone extracts visual evidence while preserving enough layout for localization.",
      },
      {
        id: "memorize-files",
        label: "They memorize every training image so the detector can look it up later.",
        correct: false,
        feedback:
          "The goal is learned reusable features, not lookup-table memorization.",
      },
      {
        id: "nms-layer",
        label: "They remove duplicate boxes through non-max suppression.",
        correct: false,
        feedback:
          "NMS is post-processing. Convolutions create the feature maps that feed the prediction heads.",
      },
    ],
  },
  {
    id: "rpn-purpose",
    stage: "Two-stage detectors",
    title: "RPN first, classifier second",
    interviewerPrompt:
      "In a two-stage detector, what is the job of the region proposal network before the classifier/refiner?",
    answerShape: [
      "Describe broad object-like proposals.",
      "Explain why recall is the first stage priority.",
      "Then mention classifier/refiner cleanup.",
    ],
    memoryCue:
      "The RPN asks where something might be. The second stage asks what it is and tightens the box.",
    durableMemory:
      "Two-stage detection protects recall by proposing possible regions before making final class decisions.",
    transferPrompt:
      "Transfer it: explain why a document scanner might first propose signature regions before classifying them.",
    masteryChecks: [
      "I can describe the RPN as a proposal stage.",
      "I can explain why it should be broad.",
      "I can distinguish RPN from classifier/refiner.",
    ],
    simulatorLabel: "Load RPN recall view",
    topicId: "rpn",
    simulatorSettings: {
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.35,
      iouThreshold: 0.45,
      showTruth: false,
    },
    choices: [
      {
        id: "propose-regions",
        label: "It proposes likely object regions broadly, then the classifier/refiner labels and adjusts them.",
        correct: true,
        feedback:
          "Correct. Stage one should be broad enough not to lose plausible privacy objects too early.",
      },
      {
        id: "final-blur",
        label: "It applies the final blur effect directly to candidate image regions.",
        correct: false,
        feedback:
          "The RPN does not render blur. It proposes regions for later classification and box refinement.",
      },
      {
        id: "single-label",
        label: "It converts the whole image into one face/not-face label.",
        correct: false,
        feedback:
          "That would be classification. The RPN is still working with multiple candidate regions.",
      },
    ],
  },
  {
    id: "selection-privacy",
    stage: "Model selection",
    title: "Choose by product risk",
    interviewerPrompt:
      "For offline street imagery where tiny faces and angled plates are costly to miss, how would you justify model choice?",
    answerShape: [
      "Name the product constraint.",
      "Compare recall and latency.",
      "Choose the family that best fits risk.",
    ],
    memoryCue:
      "Model selection starts with the product constraint. For privacy archives, recall can justify slower inference.",
    durableMemory:
      "The best model is the one whose tradeoffs match the product risk, not the one with the flashiest average metric.",
    transferPrompt:
      "Transfer it: choose between a fast and slow fraud detector when missed fraud is much more expensive than review cost.",
    masteryChecks: [
      "I can name the product constraint first.",
      "I can compare latency against miss cost.",
      "I can defend a model family using slice behavior.",
    ],
    simulatorLabel: "Load selection recall view",
    topicId: "selection",
    simulatorSettings: {
      step: "nms",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "two-stage-recall",
        label: "Prefer the candidate with stronger small-object recall, even if it is slower offline.",
        correct: true,
        feedback:
          "Correct. Offline privacy processing can spend more compute to reduce risky misses.",
      },
      {
        id: "fastest",
        label: "Always choose the fastest detector because latency is the only model-selection metric.",
        correct: false,
        feedback:
          "Latency matters, but it is not the only constraint. Here the miss cost dominates.",
      },
      {
        id: "largest",
        label: "Choose the largest model by parameter count without checking slice behavior.",
        correct: false,
        feedback:
          "Model size is not the decision. Validate the actual slice failures: tiny faces, angles, occlusion, and plates.",
      },
    ],
  },
  {
    id: "eval-slices",
    stage: "Training and evaluation",
    title: "Metrics that protect people",
    interviewerPrompt:
      "Why is one aggregate score not enough to decide whether the blurring detector is safe to ship?",
    answerShape: [
      "Name precision and recall.",
      "Explain false-negative risk.",
      "Add slice analysis and mAP.",
    ],
    memoryCue:
      "A good average can hide the exact cases that expose people. Always ask where the model fails.",
    durableMemory:
      "Evaluation must reveal the failures the product cannot tolerate, especially false negatives in hard slices.",
    transferPrompt:
      "Transfer it: explain why a pedestrian detector needs separate night, rain, and distance metrics.",
    masteryChecks: [
      "I can define precision and recall from TP/FP/FN.",
      "I can explain why false negatives are dangerous here.",
      "I can justify slice analysis beyond one aggregate score.",
    ],
    simulatorLabel: "Load evaluation recall view",
    topicId: "training-evals",
    simulatorSettings: {
      step: "nms",
      mode: "one-stage",
      confidenceThreshold: 0.7,
      iouThreshold: 0.45,
      showTruth: true,
    },
    choices: [
      {
        id: "slice-errors",
        label: "Because precision, recall, mAP, and false-negative slices can tell different safety stories.",
        correct: true,
        feedback:
          "Correct. You need both aggregate ranking quality and error analysis on the risky misses.",
      },
      {
        id: "accuracy-only",
        label: "Because accuracy alone is always identical to recall and precision.",
        correct: false,
        feedback:
          "Accuracy is not enough for detection, and it does not expose localization or miss patterns.",
      },
      {
        id: "ignore-slices",
        label: "Because slice analysis is only useful after deployment, not during evaluation.",
        correct: false,
        feedback:
          "Slice analysis is useful before and after launch. It catches hard cases hidden by averages.",
      },
    ],
  },
];

const masteryStorageKey = "blurring-system-mastery-records-v1";

function createInitialMasteryRecords() {
  return recallPrompts.reduce<Record<RecallPromptId, MasteryRecord>>((records, prompt) => {
    records[prompt.id] = {
      note: "",
      checked: [],
      reviews: 0,
    };
    return records;
  }, {} as Record<RecallPromptId, MasteryRecord>);
}

function loadMasteryRecords() {
  const fallback = createInitialMasteryRecords();

  if (typeof window === "undefined") {
    return fallback;
  }

  try {
    const stored = window.localStorage.getItem(masteryStorageKey);
    if (!stored) {
      return fallback;
    }

    const parsed = JSON.parse(stored) as Partial<Record<RecallPromptId, Partial<MasteryRecord>>>;

    return recallPrompts.reduce<Record<RecallPromptId, MasteryRecord>>((records, prompt) => {
      const storedRecord = parsed[prompt.id] ?? {};
      records[prompt.id] = {
        note: typeof storedRecord.note === "string" ? storedRecord.note : "",
        checked: Array.isArray(storedRecord.checked) ? storedRecord.checked : [],
        rating: storedRecord.rating,
        reviews: typeof storedRecord.reviews === "number" ? storedRecord.reviews : 0,
        updatedAt: typeof storedRecord.updatedAt === "string" ? storedRecord.updatedAt : undefined,
      };
      return records;
    }, {} as Record<RecallPromptId, MasteryRecord>);
  } catch {
    return fallback;
  }
}

function getReviewPlan(record: MasteryRecord) {
  if (!record.rating) {
    return "Due now: blank-page recall before looking at the answer.";
  }

  if (record.rating === "again") {
    return "Review again today, then tomorrow.";
  }

  if (record.rating === "hard") {
    return "Review tomorrow, then again in 3 days.";
  }

  return "Review in 7 days, then 30 days, 90 days, and 6 months.";
}

const learningSpine: Array<{
  id: TopicId;
  label: string;
  summary: string;
}> = [
  {
    id: "requirements",
    label: "1. Problem framing",
    summary: "Protect faces and plates before display.",
  },
  {
    id: "category",
    label: "2. ML category",
    summary: "Use detection because the output needs what and where.",
  },
  {
    id: "data",
    label: "3. Data prep",
    summary: "Collect, label, split, augment, and audit edge cases.",
  },
  {
    id: "model-dev",
    label: "4. Model development",
    summary: "Build features, detection heads, losses, and NMS.",
  },
  {
    id: "selection",
    label: "5. Model selection",
    summary: "Choose based on recall, latency, cost, and risk.",
  },
  {
    id: "training-evals",
    label: "6. Evaluation",
    summary: "Measure mAP, precision, recall, slices, and misses.",
  },
  {
    id: "blur",
    label: "7. Production loop",
    summary: "Blur, report misses, review, and retrain.",
  },
];

function App() {
  const [activeTopic, setActiveTopic] = useState<TopicId>("requirements");
  const [step, setStep] = useState<PipelineStep>("detector");
  const [mode, setMode] = useState<DetectorMode>("two-stage");
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.58);
  const [iouThreshold, setIouThreshold] = useState(0.45);
  const [blurRadius, setBlurRadius] = useState(14);
  const [blurPadding, setBlurPadding] = useState(12);
  const [blurMethod, setBlurMethod] = useState<BlurMethod>("gaussian");
  const [showTruth, setShowTruth] = useState(false);
  const [reportedIds, setReportedIds] = useState<string[]>([]);
  const [practiceResponses, setPracticeResponses] = useState<Record<string, PracticeResponse>>({});
  const [activeLifecycleMission, setActiveLifecycleMission] = useState<LifecycleStageId>("category");
  const [lifecycleAnswers, setLifecycleAnswers] = useState<Record<LifecycleStageId, string | undefined>>({
    category: undefined,
    data: undefined,
    development: undefined,
    selection: undefined,
    evaluation: undefined,
  });
  const [activeAnnotationCaseId, setActiveAnnotationCaseId] = useState(annotationCases[0].id);
  const [annotationAnswers, setAnnotationAnswers] = useState<Record<string, AnnotationIssueId | undefined>>({});
  const [modelLabMode, setModelLabMode] = useState<DetectorMode>("two-stage");
  const [modelLabSequence, setModelLabSequence] = useState<ModelBlockId[]>([]);
  const [activeSelectionScenarioId, setActiveSelectionScenarioId] =
    useState<SelectionScenarioId>("offline-privacy");
  const [selectionAnswers, setSelectionAnswers] = useState<Record<SelectionScenarioId, DetectorMode | undefined>>({
    "offline-privacy": undefined,
    "live-preview": undefined,
    "edge-device": undefined,
    "hard-slice-audit": undefined,
  });
  const [activeTrainingSignalId, setActiveTrainingSignalId] =
    useState<TrainingSignalId>("missing-label");
  const [trainingSignalAnswers, setTrainingSignalAnswers] = useState<
    Record<TrainingSignalId, TrainingSignalAnswerId | undefined>
  >({
    "wrong-class": undefined,
    "loose-box": undefined,
    "missing-label": undefined,
    "split-leakage": undefined,
  });
  const [activeTrainingLoopId, setActiveTrainingLoopId] =
    useState<TrainingLoopCaseId>("overfit");
  const [trainingLoopAnswers, setTrainingLoopAnswers] = useState<
    Record<TrainingLoopCaseId, TrainingLoopActionId | undefined>
  >({
    underfit: undefined,
    overfit: undefined,
    "early-stop": undefined,
    "slice-gap": undefined,
  });
  const [activeMetricScenarioId, setActiveMetricScenarioId] =
    useState<MetricScenarioId>("confidence-threshold");
  const [metricAnswers, setMetricAnswers] = useState<Record<MetricScenarioId, string | undefined>>({
    "iou-gate": undefined,
    "confidence-threshold": undefined,
    "pr-curve": undefined,
    "map-ranking": undefined,
  });
  const [activeEvaluationScenarioId, setActiveEvaluationScenarioId] =
    useState<EvaluationScenarioId>("recover-recall");
  const [evaluationAnswers, setEvaluationAnswers] = useState<
    Record<EvaluationScenarioId, EvaluationChoiceId | undefined>
  >({
    "recover-recall": undefined,
    "clean-preview": undefined,
    "audit-slices": undefined,
    "threshold-sweep": undefined,
  });
  const [activeFeedbackLoopId, setActiveFeedbackLoopId] =
    useState<FeedbackLoopScenarioId>("missed-tiny-face");
  const [feedbackLoopAnswers, setFeedbackLoopAnswers] = useState<
    Record<FeedbackLoopScenarioId, FeedbackLoopActionId | undefined>
  >({
    "missed-tiny-face": undefined,
    "shop-sign-false-positive": undefined,
    "slice-regression": undefined,
    "report-to-retrain": undefined,
  });
  const [activeCapstoneScenarioId, setActiveCapstoneScenarioId] =
    useState<CapstoneScenarioId>("interview-story");
  const [capstoneAnswers, setCapstoneAnswers] = useState<
    Record<CapstoneScenarioId, CapstoneChoiceId | undefined>
  >({
    "interview-story": undefined,
    "architecture-walkthrough": undefined,
    "evaluation-defense": undefined,
    "portfolio-review": undefined,
  });
  const [activeRecallPromptId, setActiveRecallPromptId] = useState<RecallPromptId>("category-output");
  const [recallAnswers, setRecallAnswers] = useState<Record<RecallPromptId, string | undefined>>({
    "category-output": undefined,
    "data-missing-label": undefined,
    "conv-features": undefined,
    "rpn-purpose": undefined,
    "selection-privacy": undefined,
    "eval-slices": undefined,
  });
  const [masteryRecords, setMasteryRecords] =
    useState<Record<RecallPromptId, MasteryRecord>>(loadMasteryRecords);

  useEffect(() => {
    window.localStorage.setItem(masteryStorageKey, JSON.stringify(masteryRecords));
  }, [masteryRecords]);

  const reports = useMemo(
    () => reportCorrections.filter((correction) => reportedIds.includes(correction.id)),
    [reportedIds],
  );

  const candidates = useMemo(
    () => [...candidateDetections[mode], ...reports],
    [mode, reports],
  );

  const visibleCandidates = useMemo(
    () =>
      candidates.filter(
        (candidate) => candidate.score >= confidenceThreshold || candidate.source === "report",
      ),
    [candidates, confidenceThreshold],
  );

  const finalDetections = useMemo(
    () => nonMaxSuppression(visibleCandidates, iouThreshold),
    [iouThreshold, visibleCandidates],
  );

  const metrics = useMemo(() => scoreDetections(finalDetections), [finalDetections]);
  const sampleIou = nearestTruthIou(finalDetections[0]);
  const activeLearning = learningContent[activeTopic];
  const activeDemo = guidedDemos[activeTopic];
  const activePractice = practiceChallenges[activeTopic];
  const activeMission =
    lifecycleMissions.find((mission) => mission.id === activeLifecycleMission) ?? lifecycleMissions[0];
  const lifecycleCompleted = lifecycleMissions.filter((mission) => {
    const answerId = lifecycleAnswers[mission.id];
    return mission.options.some((option) => option.id === answerId && option.correct);
  }).length;
  const activeAnnotationCase =
    annotationCases.find((caseItem) => caseItem.id === activeAnnotationCaseId) ?? annotationCases[0];
  const annotationMastered = annotationCases.filter(
    (caseItem) => annotationAnswers[caseItem.id] === caseItem.issue,
  ).length;
  const activeModelLabTarget = modelLabTargets[modelLabMode];
  const modelLabResult = evaluateModelLabSequence(modelLabSequence, activeModelLabTarget.sequence);
  const activeSelectionScenario =
    selectionScenarios.find((scenario) => scenario.id === activeSelectionScenarioId) ?? selectionScenarios[0];
  const selectionCompleted = selectionScenarios.filter(
    (scenario) => selectionAnswers[scenario.id] === scenario.bestMode,
  ).length;
  const activeTrainingSignal =
    trainingSignalScenarios.find((scenario) => scenario.id === activeTrainingSignalId) ??
    trainingSignalScenarios[0];
  const trainingSignalCompleted = trainingSignalScenarios.filter(
    (scenario) => trainingSignalAnswers[scenario.id] === scenario.bestAnswer,
  ).length;
  const activeTrainingLoop =
    trainingLoopScenarios.find((scenario) => scenario.id === activeTrainingLoopId) ??
    trainingLoopScenarios[0];
  const trainingLoopCompleted = trainingLoopScenarios.filter(
    (scenario) => trainingLoopAnswers[scenario.id] === scenario.bestAction,
  ).length;
  const activeMetricScenario =
    metricScenarios.find((scenario) => scenario.id === activeMetricScenarioId) ?? metricScenarios[0];
  const metricCompleted = metricScenarios.filter(
    (scenario) => metricAnswers[scenario.id] === scenario.bestChoice,
  ).length;
  const activeEvaluationScenario =
    evaluationScenarios.find((scenario) => scenario.id === activeEvaluationScenarioId) ??
    evaluationScenarios[0];
  const activeEvaluationChoiceId = evaluationAnswers[activeEvaluationScenario.id];
  const activeEvaluationSnapshot = activeEvaluationChoiceId
    ? buildEvaluationSnapshot(
        activeEvaluationScenario,
        getEvaluationOption(activeEvaluationScenario, activeEvaluationChoiceId),
      )
    : undefined;
  const evaluationCompleted = evaluationScenarios.filter(
    (scenario) => evaluationAnswers[scenario.id] === scenario.bestChoice,
  ).length;
  const activeFeedbackLoop =
    feedbackLoopScenarios.find((scenario) => scenario.id === activeFeedbackLoopId) ??
    feedbackLoopScenarios[0];
  const feedbackLoopCompleted = feedbackLoopScenarios.filter(
    (scenario) => feedbackLoopAnswers[scenario.id] === scenario.bestAction,
  ).length;
  const activeCapstoneScenario =
    capstoneScenarios.find((scenario) => scenario.id === activeCapstoneScenarioId) ??
    capstoneScenarios[0];
  const capstoneCompleted = capstoneScenarios.filter(
    (scenario) => capstoneAnswers[scenario.id] === scenario.bestChoice,
  ).length;
  const activeRecallPrompt =
    recallPrompts.find((prompt) => prompt.id === activeRecallPromptId) ?? recallPrompts[0];
  const recallCompleted = recallPrompts.filter((prompt) => {
    const answerId = recallAnswers[prompt.id];
    return prompt.choices.some((choice) => choice.id === answerId && choice.correct);
  }).length;
  const activeMasteryRecord = masteryRecords[activeRecallPrompt.id];
  const longTermReady = recallPrompts.filter((prompt) => {
    const record = masteryRecords[prompt.id];
    return (
      record.rating === "solid" &&
      record.note.trim().length >= 40 &&
      prompt.masteryChecks.every((check) => record.checked.includes(check))
    );
  }).length;
  const activePracticeResponse = practiceResponses[activeTopic] ?? {};
  const practiceSnapshot: PracticeSnapshot = {
    step,
    mode,
    confidenceThreshold,
    visibleCandidates,
    finalDetections,
    metrics,
    showTruth,
    reportedIds,
  };
  const practiceStatus = {
    mode,
    step,
    confidence: formatPercent(confidenceThreshold),
    candidates: visibleCandidates.length,
    falseNegative: metrics.falseNegative,
    reports: reportedIds.length,
  };

  function applyDemo(settings: DemoSettings) {
    setStep(settings.step);
    setMode(settings.mode);
    setConfidenceThreshold(settings.confidenceThreshold);
    setIouThreshold(settings.iouThreshold);
    setShowTruth(settings.showTruth ?? false);
    setReportedIds(settings.reportedIds ?? []);
    if (settings.blurMethod) {
      setBlurMethod(settings.blurMethod);
    }
  }

  function updatePracticeResponse(topicId: TopicId, response: PracticeResponse) {
    setPracticeResponses((current) => ({
      ...current,
      [topicId]: {
        ...current[topicId],
        ...response,
      },
    }));
  }

  function selectTopic(topicId: TopicId) {
    setActiveTopic(topicId);
    applyDemo(guidedDemos[topicId].settings);
  }

  function choosePracticeOption(choiceId: string) {
    updatePracticeResponse(activeTopic, { choiceId });
  }

  function chooseLifecycleAnswer(missionId: LifecycleStageId, answerId: string) {
    setLifecycleAnswers((current) => ({
      ...current,
      [missionId]: answerId,
    }));
  }

  function chooseAnnotationIssue(caseId: string, issueId: AnnotationIssueId) {
    setAnnotationAnswers((current) => ({
      ...current,
      [caseId]: issueId,
    }));
  }

  function chooseModelLabMode(nextMode: DetectorMode) {
    setModelLabMode(nextMode);
    setModelLabSequence([]);
  }

  function addModelLabBlock(blockId: ModelBlockId) {
    setModelLabSequence((current) => (current.includes(blockId) ? current : [...current, blockId]));
  }

  function undoModelLabBlock() {
    setModelLabSequence((current) => current.slice(0, -1));
  }

  function resetModelLab() {
    setModelLabSequence([]);
  }

  function chooseSelectionModel(scenarioId: SelectionScenarioId, selectedMode: DetectorMode) {
    setSelectionAnswers((current) => ({
      ...current,
      [scenarioId]: selectedMode,
    }));
  }

  function chooseTrainingSignal(scenarioId: TrainingSignalId, answerId: TrainingSignalAnswerId) {
    setTrainingSignalAnswers((current) => ({
      ...current,
      [scenarioId]: answerId,
    }));
  }

  function chooseTrainingLoopAction(scenarioId: TrainingLoopCaseId, actionId: TrainingLoopActionId) {
    setTrainingLoopAnswers((current) => ({
      ...current,
      [scenarioId]: actionId,
    }));
  }

  function chooseMetricAnswer(scenarioId: MetricScenarioId, answerId: string) {
    setMetricAnswers((current) => ({
      ...current,
      [scenarioId]: answerId,
    }));
  }

  function chooseEvaluationOption(scenarioId: EvaluationScenarioId, optionId: EvaluationChoiceId) {
    setEvaluationAnswers((current) => ({
      ...current,
      [scenarioId]: optionId,
    }));
  }

  function chooseFeedbackLoopAction(scenarioId: FeedbackLoopScenarioId, actionId: FeedbackLoopActionId) {
    setFeedbackLoopAnswers((current) => ({
      ...current,
      [scenarioId]: actionId,
    }));
  }

  function chooseCapstoneAnswer(scenarioId: CapstoneScenarioId, choiceId: CapstoneChoiceId) {
    setCapstoneAnswers((current) => ({
      ...current,
      [scenarioId]: choiceId,
    }));
  }

  function chooseRecallAnswer(promptId: RecallPromptId, answerId: string) {
    setRecallAnswers((current) => ({
      ...current,
      [promptId]: answerId,
    }));
  }

  function updateMasteryNote(promptId: RecallPromptId, note: string) {
    setMasteryRecords((current) => ({
      ...current,
      [promptId]: {
        ...current[promptId],
        note,
      },
    }));
  }

  function toggleMasteryCheck(promptId: RecallPromptId, check: string) {
    setMasteryRecords((current) => {
      const record = current[promptId];
      const checked = record.checked.includes(check)
        ? record.checked.filter((item) => item !== check)
        : [...record.checked, check];

      return {
        ...current,
        [promptId]: {
          ...record,
          checked,
        },
      };
    });
  }

  function rateMastery(promptId: RecallPromptId, rating: MasteryRating) {
    setMasteryRecords((current) => {
      const record = current[promptId];
      return {
        ...current,
        [promptId]: {
          ...record,
          rating,
          reviews: record.reviews + 1,
          updatedAt: new Date().toISOString(),
        },
      };
    });
  }

  function resetMasteryRecord(promptId: RecallPromptId) {
    setMasteryRecords((current) => ({
      ...current,
      [promptId]: {
        note: "",
        checked: [],
        reviews: 0,
      },
    }));
  }

  function startPractice(settings: DemoSettings) {
    applyDemo(settings);
    updatePracticeResponse(activeTopic, {
      started: true,
      checked: false,
      passed: undefined,
      choiceId: undefined,
    });
  }

  function checkPractice() {
    if (activePractice.kind !== "simulator") {
      return;
    }
    updatePracticeResponse(activeTopic, {
      checked: true,
      passed: evaluatePractice(activePractice.checkId, practiceSnapshot),
    });
  }

  function loadLifecycleMission(mission: LifecycleMission) {
    applyDemo(mission.simulatorSettings);
    const topicId: TopicId = mission.id === "development" ? "model-dev" : mission.id === "evaluation" ? "training-evals" : mission.id;
    setActiveTopic(topicId);
  }

  function loadDataPreparationView() {
    applyDemo({
      step: "detector",
      mode: "two-stage",
      confidenceThreshold: 0.58,
      iouThreshold: 0.45,
      showTruth: true,
    });
    setActiveTopic("data");
  }

  function loadModelDevelopmentView() {
    applyDemo(activeModelLabTarget.simulatorSettings);
    setActiveTopic("model-dev");
  }

  function loadSelectionView() {
    applyDemo(activeSelectionScenario.simulatorSettings);
    setActiveTopic("selection");
  }

  function loadTrainingSignalView() {
    applyDemo(activeTrainingSignal.simulatorSettings);
    setActiveTopic("training-evals");
  }

  function loadTrainingLoopView() {
    applyDemo(activeTrainingLoop.simulatorSettings);
    setActiveTopic("training-evals");
  }

  function loadMetricView() {
    applyDemo(activeMetricScenario.simulatorSettings);
    setActiveTopic("training-evals");
  }

  function loadEvaluationView() {
    const option = getEvaluationOption(
      activeEvaluationScenario,
      activeEvaluationChoiceId ?? activeEvaluationScenario.bestChoice,
    );

    applyDemo({
      step: "nms",
      mode: activeEvaluationScenario.mode,
      confidenceThreshold: option.threshold,
      iouThreshold: option.iouThreshold,
      showTruth: true,
    });
    setActiveTopic("training-evals");
  }

  function loadFeedbackLoopView() {
    applyDemo(activeFeedbackLoop.simulatorSettings);
    setActiveTopic("blur");
  }

  function loadCapstoneView() {
    applyDemo(activeCapstoneScenario.simulatorSettings);
    setActiveTopic(activeCapstoneScenario.id === "portfolio-review" ? "blur" : "training-evals");
  }

  function loadRecallView() {
    applyDemo(activeRecallPrompt.simulatorSettings);
    setActiveTopic(activeRecallPrompt.topicId);
  }

  function addReport(id: string) {
    setReportedIds((current) => (current.includes(id) ? current : [...current, id]));
    setStep("blur");
  }

  function resetReports() {
    setReportedIds([]);
  }

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Learning sections">
        <div className="brand">
          <span className="brand-mark">
            <ShieldCheck size={22} strokeWidth={2.2} />
          </span>
          <div>
            <strong>Blur Lab</strong>
            <span>Object detection for privacy</span>
          </div>
        </div>
        <nav className="topic-nav">
          {topics.map((topic) => {
            const Icon = topic.icon;
            return (
              <button
                className={activeTopic === topic.id ? "nav-item active" : "nav-item"}
                key={topic.id}
                onClick={() => selectTopic(topic.id)}
                type="button"
              >
                <Icon size={18} strokeWidth={2.1} />
                <span>{topic.label}</span>
              </button>
            );
          })}
        </nav>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <h1>Street View Blurring System</h1>
            <p>
              A working simulation of the pipeline from raw image to detections, duplicate removal,
              and privacy-preserving blur.
            </p>
          </div>
          <div className="top-actions">
            <ModeToggle mode={mode} setMode={setMode} />
            <button className="icon-button" onClick={() => setShowTruth((value) => !value)} type="button">
              {showTruth ? <EyeOff size={18} /> : <Eye size={18} />}
              {showTruth ? "Hide truth" : "Show truth"}
            </button>
          </div>
        </header>

        <section className="pipeline" aria-label="Pipeline stages">
          {pipelineSteps.map((pipelineStep, index) => (
            <button
              className={step === pipelineStep.id ? "pipeline-step active" : "pipeline-step"}
              key={pipelineStep.id}
              onClick={() => setStep(pipelineStep.id)}
              type="button"
            >
              <span className="step-index">{index + 1}</span>
              <span>
                <strong>{pipelineStep.label}</strong>
                <small>{pipelineStep.detail}</small>
              </span>
            </button>
          ))}
        </section>

        <section className="main-grid">
          <div className="canvas-panel">
            <div className="panel-heading">
              <div>
                <h2>Detection canvas</h2>
                <p>{canvasStatus(step, mode, visibleCandidates.length, finalDetections.length)}</p>
              </div>
              <div className="metric-cluster" aria-label="Current evaluation metrics">
                <MetricPill label="Precision" value={formatPercent(metrics.precision)} />
                <MetricPill label="Recall" value={formatPercent(metrics.recall)} />
                <MetricPill label="Kept boxes" value={`${finalDetections.length}`} />
              </div>
            </div>
            <SceneCanvas
              blurMethod={blurMethod}
              blurPadding={blurPadding}
              blurRadius={blurRadius}
              candidates={visibleCandidates}
              finalDetections={finalDetections}
              showTruth={showTruth}
              step={step}
            />
          </div>

          <InspectorPanel
            blurMethod={blurMethod}
            blurPadding={blurPadding}
            blurRadius={blurRadius}
            confidenceThreshold={confidenceThreshold}
            finalDetections={finalDetections}
            iouThreshold={iouThreshold}
            metrics={metrics}
            mode={mode}
            reportedIds={reportedIds}
            resetReports={resetReports}
            setBlurMethod={setBlurMethod}
            setBlurPadding={setBlurPadding}
            setBlurRadius={setBlurRadius}
            setConfidenceThreshold={setConfidenceThreshold}
            setIouThreshold={setIouThreshold}
            setMode={setMode}
            addReport={addReport}
            visibleCandidates={visibleCandidates}
          />
        </section>

        <LearningSpine activeTopic={activeTopic} onSelectTopic={selectTopic} />

        <LifecycleMissions
          activeMission={activeMission}
          answers={lifecycleAnswers}
          completed={lifecycleCompleted}
          missions={lifecycleMissions}
          onChoose={chooseLifecycleAnswer}
          onLoadMission={loadLifecycleMission}
          onSelect={setActiveLifecycleMission}
          total={lifecycleMissions.length}
        />

        <DataPreparationLab
          activeCase={activeAnnotationCase}
          answers={annotationAnswers}
          cases={annotationCases}
          mastered={annotationMastered}
          onChooseIssue={chooseAnnotationIssue}
          onLoadDataView={loadDataPreparationView}
          onSelectCase={setActiveAnnotationCaseId}
          total={annotationCases.length}
        />

        <ModelDevelopmentLab
          blocks={modelBlocks}
          mode={modelLabMode}
          onAddBlock={addModelLabBlock}
          onLoadModelView={loadModelDevelopmentView}
          onReset={resetModelLab}
          onSelectMode={chooseModelLabMode}
          onUndo={undoModelLabBlock}
          result={modelLabResult}
          sequence={modelLabSequence}
          target={activeModelLabTarget}
        />

        <ModelSelectionLab
          activeScenario={activeSelectionScenario}
          answers={selectionAnswers}
          completed={selectionCompleted}
          onChooseModel={chooseSelectionModel}
          onLoadSelectionView={loadSelectionView}
          onSelectScenario={setActiveSelectionScenarioId}
          scenarios={selectionScenarios}
          total={selectionScenarios.length}
        />

        <TrainingSignalLab
          activeScenario={activeTrainingSignal}
          answers={trainingSignalAnswers}
          completed={trainingSignalCompleted}
          onChooseSignal={chooseTrainingSignal}
          onLoadTrainingView={loadTrainingSignalView}
          onSelectScenario={setActiveTrainingSignalId}
          scenarios={trainingSignalScenarios}
          total={trainingSignalScenarios.length}
        />

        <TrainingLoopLab
          activeScenario={activeTrainingLoop}
          answers={trainingLoopAnswers}
          completed={trainingLoopCompleted}
          onChooseAction={chooseTrainingLoopAction}
          onLoadTrainingLoopView={loadTrainingLoopView}
          onSelectScenario={setActiveTrainingLoopId}
          scenarios={trainingLoopScenarios}
          total={trainingLoopScenarios.length}
        />

        <EvaluationMetricsLab
          activeScenario={activeMetricScenario}
          answers={metricAnswers}
          completed={metricCompleted}
          onChooseAnswer={chooseMetricAnswer}
          onLoadMetricView={loadMetricView}
          onSelectScenario={setActiveMetricScenarioId}
          scenarios={metricScenarios}
          total={metricScenarios.length}
        />

        <TrainingEvaluationLab
          activeScenario={activeEvaluationScenario}
          activeSnapshot={activeEvaluationSnapshot}
          answers={evaluationAnswers}
          completed={evaluationCompleted}
          onChooseOption={chooseEvaluationOption}
          onLoadEvaluationView={loadEvaluationView}
          onSelectScenario={setActiveEvaluationScenarioId}
          scenarios={evaluationScenarios}
          total={evaluationScenarios.length}
        />

        <FeedbackLoopLab
          activeScenario={activeFeedbackLoop}
          answers={feedbackLoopAnswers}
          completed={feedbackLoopCompleted}
          onChooseAction={chooseFeedbackLoopAction}
          onLoadFeedbackView={loadFeedbackLoopView}
          onSelectScenario={setActiveFeedbackLoopId}
          scenarios={feedbackLoopScenarios}
          total={feedbackLoopScenarios.length}
        />

        <CapstoneLab
          activeScenario={activeCapstoneScenario}
          answers={capstoneAnswers}
          completed={capstoneCompleted}
          onChooseAnswer={chooseCapstoneAnswer}
          onLoadCapstoneView={loadCapstoneView}
          onSelectScenario={setActiveCapstoneScenarioId}
          scenarios={capstoneScenarios}
          total={capstoneScenarios.length}
        />

        <RecallDrill
          activePrompt={activeRecallPrompt}
          answers={recallAnswers}
          completed={recallCompleted}
          onChooseAnswer={chooseRecallAnswer}
          onLoadRecallView={loadRecallView}
          onSelectPrompt={setActiveRecallPromptId}
          prompts={recallPrompts}
          total={recallPrompts.length}
        />

        <LongTermMasteryLab
          activePrompt={activeRecallPrompt}
          completed={longTermReady}
          onLoadRecallView={loadRecallView}
          onRate={rateMastery}
          onReset={resetMasteryRecord}
          onToggleCheck={toggleMasteryCheck}
          onUpdateNote={updateMasteryNote}
          record={activeMasteryRecord}
          total={recallPrompts.length}
        />

        <section className="learning-layout">
          <article className="learning-panel">
            <div className="section-label">
              <BookOpen size={16} />
              Build intuition
            </div>
            <h2>{activeLearning.title}</h2>
            <p>{activeLearning.body}</p>
            <ul>
              {activeLearning.bullets.map((bullet) => (
                <li key={bullet}>{bullet}</li>
              ))}
            </ul>
            <div className="insight-box">
              <CheckCircle2 size={18} />
              <span>{activeLearning.insight}</span>
            </div>
            <div className="interview-box">
              <strong>Interview framing</strong>
              <span>{activeLearning.interviewAnswer}</span>
            </div>
            <PracticeLab
              challenge={activePractice}
              onCheck={checkPractice}
              onChoose={choosePracticeOption}
              onStart={startPractice}
              response={activePracticeResponse}
              status={practiceStatus}
            />
            <GuidedDemo demo={activeDemo} onRun={() => applyDemo(activeDemo.settings)} />
          </article>

          <div className="math-grid" aria-label="Mathematical intuition cards">
            <MathCard
              title="Bounding box"
              formula="box = (x, y, w, h)"
              body="The detector predicts numeric coordinates, so localization is regression."
              value={`${truthObjects.length} privacy objects`}
            />
            <MathCard
              title="IoU overlap"
              formula="IoU = overlap / union"
              body="A prediction counts as a match only if it overlaps the true object enough."
              value={formatPercent(sampleIou)}
            />
            <MathCard
              title="Non-max suppression"
              formula="keep high score, remove overlap"
              body="NMS turns many nearby proposals into one clean box per object."
              value={`${visibleCandidates.length} -> ${finalDetections.length}`}
            />
            <MathCard
              title="Precision / recall"
              formula="P = TP/(TP+FP), R = TP/(TP+FN)"
              body="Privacy systems often tune thresholds toward recall, then use QA to control false positives."
              value={`${metrics.truePositive} TP, ${metrics.falseNegative} FN`}
            />
          </div>
        </section>

        <section className="systems-grid">
          <DetectorComparison activeMode={mode} />
          <DataPrepFlow />
          <ModelDevelopmentMap />
          <EvaluationPanel />
        </section>
      </main>
    </div>
  );
}

function LifecycleMissions({
  missions,
  activeMission,
  answers,
  completed,
  total,
  onSelect,
  onChoose,
  onLoadMission,
}: {
  missions: LifecycleMission[];
  activeMission: LifecycleMission;
  answers: Record<LifecycleStageId, string | undefined>;
  completed: number;
  total: number;
  onSelect: (missionId: LifecycleStageId) => void;
  onChoose: (missionId: LifecycleStageId, answerId: string) => void;
  onLoadMission: (mission: LifecycleMission) => void;
}) {
  const selectedAnswer = activeMission.options.find((option) => option.id === answers[activeMission.id]);

  return (
    <section className="mission-board" aria-label="Hands-on ML lifecycle missions">
      <div className="mission-header">
        <div>
          <div className="section-label">
            <Target size={16} />
            Project workflow
          </div>
          <h2>Practice the ML lifecycle through this blurring system</h2>
        </div>
        <div className="mission-progress" aria-label="Lifecycle mission progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>mastered</span>
        </div>
      </div>

      <div className="mission-tabs" role="tablist" aria-label="ML lifecycle mission stages">
        {missions.map((mission) => {
          const answerId = answers[mission.id];
          const isCorrect = mission.options.some((option) => option.id === answerId && option.correct);
          return (
            <button
              aria-selected={activeMission.id === mission.id}
              className={[
                "mission-tab",
                activeMission.id === mission.id ? "active" : "",
                isCorrect ? "complete" : "",
              ]
                .filter(Boolean)
                .join(" ")}
              key={mission.id}
              onClick={() => onSelect(mission.id)}
              role="tab"
              type="button"
            >
              <span>{mission.label}</span>
              <strong>{mission.concept}</strong>
            </button>
          );
        })}
      </div>

      <div className="mission-detail">
        <div className="mission-copy">
          <span>{activeMission.task}</span>
          <h3>{activeMission.concept}</h3>
          <p>{activeMission.prompt}</p>
          <button className="secondary-action" onClick={() => onLoadMission(activeMission)} type="button">
            {activeMission.simulatorLabel}
          </button>
        </div>

        <div className="mission-options">
          {activeMission.options.map((option) => {
            const hasAnswered = Boolean(selectedAnswer);
            const isSelected = selectedAnswer?.id === option.id;
            const className = [
              "mission-option",
              isSelected ? "selected" : "",
              hasAnswered && option.correct ? "correct" : "",
              hasAnswered && isSelected && !option.correct ? "incorrect" : "",
            ]
              .filter(Boolean)
              .join(" ");

            return (
              <button
                className={className}
                key={option.id}
                onClick={() => onChoose(activeMission.id, option.id)}
                type="button"
              >
                {option.label}
              </button>
            );
          })}
        </div>

        <div className="mission-feedback">
          {selectedAnswer ? (
            <div className={selectedAnswer.correct ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedAnswer.correct ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedAnswer.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose an answer first, then load the simulator view to connect the idea to the canvas.</span>
            </div>
          )}
          <div className="memory-cue">
            <CheckCircle2 size={16} />
            <span>{activeMission.memoryCue}</span>
          </div>
        </div>
      </div>
    </section>
  );
}

function DataPreparationLab({
  cases,
  activeCase,
  answers,
  mastered,
  total,
  onSelectCase,
  onChooseIssue,
  onLoadDataView,
}: {
  cases: AnnotationCase[];
  activeCase: AnnotationCase;
  answers: Record<string, AnnotationIssueId | undefined>;
  mastered: number;
  total: number;
  onSelectCase: (caseId: string) => void;
  onChooseIssue: (caseId: string, issueId: AnnotationIssueId) => void;
  onLoadDataView: () => void;
}) {
  const selectedIssue = answers[activeCase.id];
  const selectedIsCorrect = selectedIssue === activeCase.issue;
  const boxStyle = {
    left: `${(activeCase.box.x / CANVAS_WIDTH) * 100}%`,
    top: `${(activeCase.box.y / CANVAS_HEIGHT) * 100}%`,
    width: `${(activeCase.box.w / CANVAS_WIDTH) * 100}%`,
    height: `${(activeCase.box.h / CANVAS_HEIGHT) * 100}%`,
  };

  return (
    <section className="data-lab" aria-label="Hands-on data preparation lab" data-testid="data-prep-lab">
      <div className="data-lab-header">
        <div>
          <div className="section-label">
            <Database size={16} />
            Data preparation lab
          </div>
          <h2>Inspect labels before blaming the model</h2>
          <p>
            Practice the annotation QA loop: decide whether the label is usable, then connect that
            decision to recall, IoU, class confusion, and training data quality.
          </p>
        </div>
        <div className="mission-progress" aria-label="Annotation QA progress">
          <strong>
            {mastered}/{total}
          </strong>
          <span>labels fixed</span>
        </div>
      </div>

      <div className="annotation-layout">
        <div className="annotation-cases" role="tablist" aria-label="Annotation QA cases">
          {cases.map((caseItem) => {
            const answer = answers[caseItem.id];
            const complete = answer === caseItem.issue;
            return (
              <button
                aria-selected={activeCase.id === caseItem.id}
                className={[
                  "annotation-case-tab",
                  activeCase.id === caseItem.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-annotation-case-id={caseItem.id}
                key={caseItem.id}
                onClick={() => onSelectCase(caseItem.id)}
                role="tab"
                type="button"
              >
                <span>{caseItem.objectLabel}</span>
                <strong>{caseItem.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="annotation-workbench">
          <div className="annotation-copy">
            <span>{activeCase.objectLabel}</span>
            <h3>{activeCase.title}</h3>
            <p>{activeCase.prompt}</p>
          </div>

          <div className="annotation-preview" aria-label={`${activeCase.title} annotation preview`}>
            <div className="annotation-scene">
              <span className="scene-band sky" />
              <span className="scene-band buildings" />
              <span className="scene-band road" />
              <span className="scene-object person" />
              <span className="scene-object car" />
              <div
                className={activeCase.issue === "missing-label" ? "annotation-box missing" : "annotation-box"}
                style={boxStyle}
              >
                <span>{activeCase.classLabel}</span>
              </div>
            </div>
          </div>

          <div className="issue-grid" aria-label="Choose annotation issue">
            {annotationIssueOrder.map((issueId) => {
              const hasAnswered = Boolean(selectedIssue);
              const isSelected = selectedIssue === issueId;
              const className = [
                "issue-button",
                isSelected ? "selected" : "",
                hasAnswered && issueId === activeCase.issue ? "correct" : "",
                hasAnswered && isSelected && issueId !== activeCase.issue ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-annotation-issue-id={issueId}
                  key={issueId}
                  onClick={() => onChooseIssue(activeCase.id, issueId)}
                  type="button"
                >
                  <strong>{annotationIssueLabels[issueId]}</strong>
                  <span>{annotationIssueHints[issueId]}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="annotation-feedback-panel">
          {selectedIssue ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>
                {selectedIsCorrect
                  ? `${activeCase.impact} ${activeCase.fix}`
                  : `Not quite. This case is ${annotationIssueLabels[activeCase.issue].toLowerCase()}: ${
                      activeCase.fix
                    }`}
              </span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Pick the label issue first. Then compare the same box across annotation formats.</span>
            </div>
          )}

          <div className="format-grid" aria-label="Annotation format examples">
            <AnnotationFormatCard label="COCO bbox" value={formatCocoBox(activeCase.box)} />
            <AnnotationFormatCard label="Pascal VOC" value={formatPascalBox(activeCase.box)} />
            <AnnotationFormatCard
              label="YOLO normalized"
              value={formatYoloBox(activeCase.classId, activeCase.box)}
            />
          </div>

          <button className="secondary-action" data-action="load-data-view" onClick={onLoadDataView} type="button">
            Load data QA view
          </button>
        </div>
      </div>
    </section>
  );
}

function AnnotationFormatCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="format-card">
      <span>{label}</span>
      <code>{value}</code>
    </div>
  );
}

function ModelDevelopmentLab({
  blocks,
  mode,
  target,
  sequence,
  result,
  onSelectMode,
  onAddBlock,
  onUndo,
  onReset,
  onLoadModelView,
}: {
  blocks: Record<ModelBlockId, ModelBlock>;
  mode: DetectorMode;
  target: ModelLabTarget;
  sequence: ModelBlockId[];
  result: ModelLabResult;
  onSelectMode: (mode: DetectorMode) => void;
  onAddBlock: (blockId: ModelBlockId) => void;
  onUndo: () => void;
  onReset: () => void;
  onLoadModelView: () => void;
}) {
  const nextBlock = result.nextExpected ? blocks[result.nextExpected] : undefined;

  return (
    <section className="model-lab" aria-label="Hands-on model development lab" data-testid="model-dev-lab">
      <div className="model-lab-header">
        <div>
          <div className="section-label">
            <Layers size={16} />
            Model development lab
          </div>
          <h2>Assemble the detector architecture</h2>
          <p>
            Build the inference path from pixels to blur-ready boxes, then compare why two-stage
            and one-stage detectors use different heads.
          </p>
        </div>
        <div className="mission-progress" aria-label="Model development progress">
          <strong>
            {result.aligned}/{result.total}
          </strong>
          <span>in order</span>
        </div>
      </div>

      <div className="model-lab-layout">
        <div className="model-lab-bank">
          <div className="model-mode-switch" aria-label="Choose detector architecture">
            {(["two-stage", "one-stage"] as DetectorMode[]).map((detectorMode) => (
              <button
                aria-pressed={mode === detectorMode}
                className={mode === detectorMode ? "active" : ""}
                data-model-mode={detectorMode}
                key={detectorMode}
                onClick={() => onSelectMode(detectorMode)}
                type="button"
              >
                {detectorMode === "two-stage" ? "Two-stage" : "One-stage"}
              </button>
            ))}
          </div>

          <div className="model-target-copy">
            <span>{target.mode === "two-stage" ? "Proposal-first path" : "Dense prediction path"}</span>
            <h3>{target.title}</h3>
            <p>{target.subtitle}</p>
          </div>

          <div className="model-block-bank" aria-label="Architecture blocks">
            {modelBlockOrder.map((blockId) => {
              const block = blocks[blockId];
              const selected = sequence.includes(blockId);
              const expectedForMode = target.sequence.includes(blockId);
              const className = [
                "model-block-button",
                selected ? "selected" : "",
                !expectedForMode ? "distractor" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-model-block-id={blockId}
                  disabled={selected}
                  key={blockId}
                  onClick={() => onAddBlock(blockId)}
                  type="button"
                >
                  <span>{block.label}</span>
                  <strong>{block.title}</strong>
                  <small>{block.role}</small>
                </button>
              );
            })}
          </div>
        </div>

        <div className="architecture-builder">
          <div className="architecture-track" aria-label="Assembled architecture sequence">
            {target.sequence.map((expectedId, index) => {
              const placedId = sequence[index];
              const placedBlock = placedId ? blocks[placedId] : undefined;
              const state = !placedId ? "empty" : placedId === expectedId ? "correct" : "incorrect";

              return (
                <div
                  className={`architecture-slot ${state}`}
                  data-architecture-slot={index + 1}
                  key={`${expectedId}-${index}`}
                >
                  <span>{index + 1}</span>
                  <strong>{placedBlock?.label ?? "Waiting"}</strong>
                  <small>{placedBlock?.role ?? blocks[expectedId].role}</small>
                </div>
              );
            })}
            {sequence.slice(target.sequence.length).map((extraId, index) => (
              <div className="architecture-slot incorrect" data-architecture-extra={extraId} key={extraId}>
                <span>{target.sequence.length + index + 1}</span>
                <strong>{blocks[extraId].label}</strong>
                <small>Extra block</small>
              </div>
            ))}
          </div>

          <div className="builder-actions">
            <button
              className="secondary-action"
              data-action="model-undo"
              disabled={sequence.length === 0}
              onClick={onUndo}
              type="button"
            >
              Undo last
            </button>
            <button
              className="secondary-action"
              data-action="model-reset"
              disabled={sequence.length === 0}
              onClick={onReset}
              type="button"
            >
              Reset
            </button>
          </div>
        </div>

        <div className="model-lab-feedback">
          {result.isCorrect ? (
            <div className="practice-feedback correct">
              <CheckCircle2 size={17} />
              <span>{target.success}</span>
            </div>
          ) : result.firstMismatch ? (
            <div className="practice-feedback incorrect">
              <AlertTriangle size={17} />
              <span>
                Expected{" "}
                <strong>
                  {result.firstMismatch.expected
                    ? blocks[result.firstMismatch.expected].label
                    : "the sequence to finish"}
                </strong>
                , but got <strong>{blocks[result.firstMismatch.actual].label}</strong>. {target.hint}
              </span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>
                {nextBlock
                  ? `Next concept: ${nextBlock.title}. ${nextBlock.detail}`
                  : "The architecture is assembled. Compare it with the simulator view."}
              </span>
            </div>
          )}

          <div className="model-concept-card">
            <span>Interview cue</span>
            <strong>{nextBlock ? nextBlock.title : blocks[target.sequence[target.sequence.length - 1]].title}</strong>
            <p>{nextBlock ? nextBlock.interviewCue : target.hint}</p>
          </div>

          <div className="model-equation">
            <span>{target.mode === "two-stage" ? "Two-stage" : "One-stage"} summary</span>
            <code>{target.sequence.map((blockId) => blocks[blockId].label).join(" -> ")}</code>
          </div>

          <button
            className="secondary-action"
            data-action="load-model-view"
            onClick={onLoadModelView}
            type="button"
          >
            {target.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function ModelSelectionLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseModel,
  onLoadSelectionView,
}: {
  scenarios: SelectionScenario[];
  activeScenario: SelectionScenario;
  answers: Record<SelectionScenarioId, DetectorMode | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: SelectionScenarioId) => void;
  onChooseModel: (scenarioId: SelectionScenarioId, selectedMode: DetectorMode) => void;
  onLoadSelectionView: () => void;
}) {
  const selectedMode = answers[activeScenario.id];
  const selectedIsCorrect = selectedMode === activeScenario.bestMode;
  const selectedFeedback = selectedMode
    ? selectedIsCorrect
      ? activeScenario.feedback.correct
      : selectedMode === "one-stage"
        ? activeScenario.feedback.oneStage
        : activeScenario.feedback.twoStage
    : undefined;

  return (
    <section className="selection-lab" aria-label="Hands-on model selection lab" data-testid="model-selection-lab">
      <div className="selection-lab-header">
        <div>
          <div className="section-label">
            <Gauge size={16} />
            Model selection lab
          </div>
          <h2>Choose the detector from product constraints</h2>
          <p>
            Compare one-stage and two-stage models against recall, latency, cost, and hard-slice
            risk, then make the model-selection call you would defend in an interview.
          </p>
        </div>
        <div className="mission-progress" aria-label="Model selection progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>decisions</span>
        </div>
      </div>

      <div className="selection-layout">
        <div className="selection-scenarios" role="tablist" aria-label="Model selection scenarios">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestMode;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "selection-scenario-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-selection-scenario-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>{scenario.productGoal}</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="selection-case">
          <div className="selection-copy">
            <span>Scenario</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.context}</p>
          </div>

          <div className="constraint-list" aria-label="Selection constraints">
            {activeScenario.constraints.map((constraint) => (
              <div className="constraint-chip" key={constraint}>
                <CheckCircle2 size={15} />
                <span>{constraint}</span>
              </div>
            ))}
          </div>

          <div className="selection-choice-grid" aria-label="Choose model family">
            {(["one-stage", "two-stage"] as DetectorMode[]).map((detectorMode) => {
              const isSelected = selectedMode === detectorMode;
              const isCorrect = detectorMode === activeScenario.bestMode;
              const hasAnswered = Boolean(selectedMode);
              const className = [
                "selection-choice",
                isSelected ? "selected" : "",
                hasAnswered && isCorrect ? "correct" : "",
                hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-selection-mode={detectorMode}
                  key={detectorMode}
                  onClick={() => onChooseModel(activeScenario.id, detectorMode)}
                  type="button"
                >
                  <strong>{detectorMode === "one-stage" ? "Choose one-stage" : "Choose two-stage"}</strong>
                  <span>
                    {detectorMode === "one-stage"
                      ? "Faster dense prediction, simpler deployment."
                      : "Proposal-first path, stronger hard-object recall story."}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="tradeoff-panel">
          <div className="tradeoff-table" aria-label="Model selection tradeoff comparison">
            {activeScenario.tradeoffs.map((tradeoff) => (
              <div className="tradeoff-row" key={tradeoff.metric}>
                <strong>{tradeoff.metric}</strong>
                <span>{tradeoff.oneStage}</span>
                <span>{tradeoff.twoStage}</span>
                <em>{tradeoff.decisionCue}</em>
              </div>
            ))}
          </div>

          {selectedMode ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedFeedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>
                Choose the detector family that best satisfies the scenario. The best answer depends
                on product constraints, not model fashion.
              </span>
            </div>
          )}

          <div className="model-equation">
            <span>Interview framing</span>
            <code>
              Choose {activeScenario.bestMode} because {activeScenario.productGoal.toLowerCase()}
            </code>
          </div>

          <button
            className="secondary-action"
            data-action="load-selection-view"
            onClick={onLoadSelectionView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function TrainingSignalLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseSignal,
  onLoadTrainingView,
}: {
  scenarios: TrainingSignalScenario[];
  activeScenario: TrainingSignalScenario;
  answers: Record<TrainingSignalId, TrainingSignalAnswerId | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: TrainingSignalId) => void;
  onChooseSignal: (scenarioId: TrainingSignalId, answerId: TrainingSignalAnswerId) => void;
  onLoadTrainingView: () => void;
}) {
  const selectedAnswerId = answers[activeScenario.id];
  const selectedChoice = activeScenario.choices.find((choice) => choice.id === selectedAnswerId);
  const selectedIsCorrect = selectedAnswerId === activeScenario.bestAnswer;
  const bestChoice = activeScenario.choices.find((choice) => choice.id === activeScenario.bestAnswer);

  return (
    <section
      className="training-signal-lab"
      aria-label="Hands-on training signal lab"
      data-testid="training-signal-lab"
    >
      <div className="training-signal-header">
        <div>
          <div className="section-label">
            <Target size={16} />
            Training signal lab
          </div>
          <h2>Diagnose what the detector is being taught</h2>
          <p>
            Before training feels intuitive, practice reading one sample and naming which signal
            it sends to the model: class, box, background, or evaluation split.
          </p>
        </div>
        <div className="mission-progress" aria-label="Training signal progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>signals diagnosed</span>
        </div>
      </div>

      <div className="training-signal-layout">
        <div className="training-signal-tabs" role="tablist" aria-label="Training signal cases">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestAnswer;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "training-signal-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-training-signal-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>Training case</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="training-signal-case">
          <div className="training-signal-copy">
            <span>Sample inspection</span>
            <h3>{activeScenario.title}</h3>
            <strong>{activeScenario.sample}</strong>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="training-choice-grid" aria-label="Choose corrupted training signal">
            {activeScenario.choices.map((choice) => {
              const isSelected = selectedAnswerId === choice.id;
              const isCorrect = choice.id === activeScenario.bestAnswer;
              const hasAnswered = Boolean(selectedAnswerId);

              return (
                <button
                  className={[
                    "training-choice",
                    isSelected ? "selected" : "",
                    hasAnswered && isCorrect ? "correct" : "",
                    hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  data-training-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseSignal(activeScenario.id, choice.id)}
                  type="button"
                >
                  <span>{choice.signal}</span>
                  <strong>{choice.label}</strong>
                </button>
              );
            })}
          </div>
        </div>

        <div className="training-signal-panel">
          <div className="signal-equation" aria-label="Detector training loss">
            <code>detector loss = class loss + box loss + objectness/background loss</code>
          </div>

          {selectedChoice ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose the signal first. The goal is to diagnose the training target, not guess the fix.</span>
            </div>
          )}

          <div className="signal-takeaway-grid">
            <div>
              <span>Correct diagnosis</span>
              <strong>{bestChoice?.label}</strong>
            </div>
            <div>
              <span>Product risk</span>
              <strong>{activeScenario.productRisk}</strong>
            </div>
            <div>
              <span>Repair</span>
              <strong>{activeScenario.repair}</strong>
            </div>
          </div>

          <div className="interview-box compact">
            <strong>Interview answer</strong>
            <span>{selectedIsCorrect ? activeScenario.interviewAnswer : activeScenario.memoryCue}</span>
          </div>

          <button
            className="secondary-action"
            data-action="load-training-signal-view"
            onClick={onLoadTrainingView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function TrainingLoopLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseAction,
  onLoadTrainingLoopView,
}: {
  scenarios: TrainingLoopScenario[];
  activeScenario: TrainingLoopScenario;
  answers: Record<TrainingLoopCaseId, TrainingLoopActionId | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: TrainingLoopCaseId) => void;
  onChooseAction: (scenarioId: TrainingLoopCaseId, actionId: TrainingLoopActionId) => void;
  onLoadTrainingLoopView: () => void;
}) {
  const selectedActionId = answers[activeScenario.id];
  const selectedChoice = activeScenario.choices.find((choice) => choice.id === selectedActionId);
  const selectedIsCorrect = selectedActionId === activeScenario.bestAction;
  const bestEpoch = activeScenario.curve.reduce((best, point) =>
    point.valLoss < best.valLoss ? point : best,
  );
  const finalPoint = activeScenario.curve[activeScenario.curve.length - 1];

  return (
    <section
      className="training-loop-lab"
      aria-label="Hands-on training loop lab"
      data-testid="training-loop-lab"
    >
      <div className="training-loop-header">
        <div>
          <div className="section-label">
            <Gauge size={16} />
            Training loop lab
          </div>
          <h2>Read the curve before choosing the fix</h2>
          <p>
            Practice the detector training loop: batch, forward pass, loss, update, validation,
            checkpoint choice, and slice repair.
          </p>
        </div>
        <div className="mission-progress" aria-label="Training loop progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>curves diagnosed</span>
        </div>
      </div>

      <div className="training-loop-layout">
        <div className="training-loop-tabs" role="tablist" aria-label="Training loop cases">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestAction;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "training-loop-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-training-loop-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>Curve case</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="training-loop-case">
          <div className="training-loop-copy">
            <span>{activeScenario.pattern}</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="training-recipe" aria-label="Training loop recipe">
            <code>batch</code>
            <code>forward</code>
            <code>loss</code>
            <code>backprop</code>
            <code>update</code>
            <code>validate</code>
          </div>

          <div className="training-curve" aria-label="Training and validation curve">
            <div className="curve-bars">
              {activeScenario.curve.map((point) => (
                <div className="curve-epoch" key={point.epoch}>
                  <div className="curve-pair">
                    <span
                      className="train-bar"
                      style={{ height: `${Math.round(18 + point.trainLoss * 76)}px` }}
                    />
                    <span
                      className="val-bar"
                      style={{ height: `${Math.round(18 + point.valLoss * 76)}px` }}
                    />
                  </div>
                  <strong>E{point.epoch}</strong>
                  <small>{formatPercent(point.sliceRecall)} slice R</small>
                </div>
              ))}
            </div>
            <div className="curve-legend">
              <span><i className="train-dot" /> Train loss</span>
              <span><i className="val-dot" /> Val loss</span>
            </div>
          </div>
        </div>

        <div className="training-loop-panel">
          <div className="loop-metric-grid" aria-label="Training curve summary">
            <MetricCardCompact label="Best epoch" value={`E${bestEpoch.epoch}`} />
            <MetricCardCompact label="Final train loss" value={finalPoint.trainLoss.toFixed(2)} />
            <MetricCardCompact label="Final val loss" value={finalPoint.valLoss.toFixed(2)} />
            <MetricCardCompact label="Final slice recall" value={formatPercent(finalPoint.sliceRecall)} />
          </div>

          <div className="training-loop-choice-grid" aria-label="Choose training loop response">
            {activeScenario.choices.map((choice) => {
              const isSelected = selectedActionId === choice.id;
              const isCorrect = choice.id === activeScenario.bestAction;
              const hasAnswered = Boolean(selectedActionId);

              return (
                <button
                  className={[
                    "training-loop-choice",
                    isSelected ? "selected" : "",
                    hasAnswered && isCorrect ? "correct" : "",
                    hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  data-training-loop-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseAction(activeScenario.id, choice.id)}
                  type="button"
                >
                  <span>{choice.cue}</span>
                  <strong>{choice.label}</strong>
                </button>
              );
            })}
          </div>

          {selectedChoice ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Read the train/validation pattern first, then choose the next training action.</span>
            </div>
          )}

          <div className="loop-diagnosis">
            <div>
              <span>Diagnosis</span>
              <strong>{activeScenario.diagnosis}</strong>
            </div>
            <div>
              <span>Repair loop</span>
              <strong>{activeScenario.repair}</strong>
            </div>
          </div>

          <div className="interview-box compact">
            <strong>Interview answer</strong>
            <span>{selectedIsCorrect ? activeScenario.interviewAnswer : "Name the curve pattern before naming the fix."}</span>
          </div>

          <button
            className="secondary-action"
            data-action="load-training-loop-view"
            onClick={onLoadTrainingLoopView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function EvaluationMetricsLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseAnswer,
  onLoadMetricView,
}: {
  scenarios: MetricScenario[];
  activeScenario: MetricScenario;
  answers: Record<MetricScenarioId, string | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: MetricScenarioId) => void;
  onChooseAnswer: (scenarioId: MetricScenarioId, answerId: string) => void;
  onLoadMetricView: () => void;
}) {
  const selectedAnswerId = answers[activeScenario.id];
  const selectedChoice = activeScenario.choices.find((choice) => choice.id === selectedAnswerId);
  const selectedIsCorrect = selectedAnswerId === activeScenario.bestChoice;

  return (
    <section
      className="metrics-lab"
      aria-label="Hands-on evaluation metrics lab"
      data-testid="evaluation-metrics-lab"
    >
      <div className="metrics-lab-header">
        <div>
          <div className="section-label">
            <SlidersHorizontal size={16} />
            Evaluation metrics lab
          </div>
          <h2>Choose the metric that answers the product question</h2>
          <p>
            Practice IoU gates, confidence thresholds, precision-recall curves, and mAP through
            the privacy risk of missed faces and plates.
          </p>
        </div>
        <div className="mission-progress" aria-label="Evaluation metrics progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>metric calls</span>
        </div>
      </div>

      <div className="metrics-layout">
        <div className="metrics-tabs" role="tablist" aria-label="Evaluation metric cases">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestChoice;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "metrics-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-metric-scenario-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>{scenario.concept}</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="metrics-case">
          <div className="metrics-copy">
            <span>{activeScenario.concept}</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="metric-evidence-grid" aria-label="Metric evidence">
            {activeScenario.evidence.map((item) => (
              <div className="metric-evidence-card" key={item.label}>
                <span>{item.label}</span>
                <strong>{item.metric}</strong>
                <small>{item.meaning}</small>
              </div>
            ))}
          </div>

          <div className="metric-formula-grid" aria-label="Evaluation formulas">
            <code>IoU = overlap / union</code>
            <code>precision = TP / (TP + FP)</code>
            <code>recall = TP / (TP + FN)</code>
            <code>mAP = area under PR curve</code>
          </div>
        </div>

        <div className="metrics-panel">
          <div className="metric-choice-grid" aria-label="Choose metric interpretation">
            {activeScenario.choices.map((choice) => {
              const isSelected = selectedAnswerId === choice.id;
              const isCorrect = choice.id === activeScenario.bestChoice;
              const hasAnswered = Boolean(selectedAnswerId);

              return (
                <button
                  className={[
                    "metric-choice",
                    isSelected ? "selected" : "",
                    hasAnswered && isCorrect ? "correct" : "",
                    hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  data-metric-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseAnswer(activeScenario.id, choice.id)}
                  type="button"
                >
                  <span>{choice.cue}</span>
                  <strong>{choice.label}</strong>
                </button>
              );
            })}
          </div>

          {selectedChoice ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose the metric interpretation that best answers the product risk.</span>
            </div>
          )}

          <div className="metric-takeaway">
            <span>Memory cue</span>
            <strong>{activeScenario.memoryCue}</strong>
          </div>

          <div className="interview-box compact">
            <strong>Interview answer</strong>
            <span>{selectedIsCorrect ? activeScenario.interviewAnswer : "Name the product risk, then choose the metric that exposes it."}</span>
          </div>

          <button
            className="secondary-action"
            data-action="load-metric-view"
            onClick={onLoadMetricView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function TrainingEvaluationLab({
  scenarios,
  activeScenario,
  answers,
  activeSnapshot,
  completed,
  total,
  onSelectScenario,
  onChooseOption,
  onLoadEvaluationView,
}: {
  scenarios: EvaluationScenario[];
  activeScenario: EvaluationScenario;
  answers: Record<EvaluationScenarioId, EvaluationChoiceId | undefined>;
  activeSnapshot?: EvaluationSnapshot;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: EvaluationScenarioId) => void;
  onChooseOption: (scenarioId: EvaluationScenarioId, optionId: EvaluationChoiceId) => void;
  onLoadEvaluationView: () => void;
}) {
  const selectedChoice = answers[activeScenario.id];
  const selectedIsCorrect = selectedChoice === activeScenario.bestChoice;
  const previewSnapshot =
    activeSnapshot ?? buildEvaluationSnapshot(activeScenario, activeScenario.options[1]);

  return (
    <section className="eval-lab" aria-label="Hands-on training and evaluation lab" data-testid="training-eval-lab">
      <div className="eval-lab-header">
        <div>
          <div className="section-label">
            <CheckCircle2 size={16} />
            Training and evaluation lab
          </div>
          <h2>Predict precision, recall, and misses</h2>
          <p>
            Choose an evaluation operating point, then inspect how thresholding changes true
            positives, false positives, false negatives, precision, and recall.
          </p>
        </div>
        <div className="mission-progress" aria-label="Training evaluation progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>eval calls</span>
        </div>
      </div>

      <div className="eval-layout">
        <div className="eval-scenarios" role="tablist" aria-label="Evaluation scenarios">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestChoice;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "eval-scenario-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-eval-scenario-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>{scenario.mode === "two-stage" ? "Two-stage eval" : "One-stage eval"}</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="eval-case">
          <div className="eval-copy">
            <span>{activeScenario.goal}</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="eval-choice-grid" aria-label="Choose evaluation threshold policy">
            {activeScenario.options.map((option) => {
              const snapshot = buildEvaluationSnapshot(activeScenario, option);
              const isSelected = selectedChoice === option.id;
              const isCorrect = option.id === activeScenario.bestChoice;
              const hasAnswered = Boolean(selectedChoice);
              const className = [
                "eval-choice",
                isSelected ? "selected" : "",
                hasAnswered && isCorrect ? "correct" : "",
                hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-eval-option-id={option.id}
                  key={option.id}
                  onClick={() => onChooseOption(activeScenario.id, option.id)}
                  type="button"
                >
                  <span>{formatPercent(option.threshold)} threshold</span>
                  <strong>{option.label}</strong>
                  <small>{option.note}</small>
                  <em>
                    P {formatPercent(snapshot.metrics.precision)} / R {formatPercent(snapshot.metrics.recall)}
                  </em>
                </button>
              );
            })}
          </div>
        </div>

        <div className="eval-results-panel">
          <div className="eval-metric-grid" aria-label="Evaluation metric preview">
            <MetricCardCompact label="Precision" value={formatPercent(previewSnapshot.metrics.precision)} />
            <MetricCardCompact label="Recall" value={formatPercent(previewSnapshot.metrics.recall)} />
            <MetricCardCompact label="TP" value={`${previewSnapshot.metrics.truePositive}`} />
            <MetricCardCompact label="FP / FN" value={`${previewSnapshot.metrics.falsePositive} / ${previewSnapshot.metrics.falseNegative}`} />
          </div>

          {selectedChoice ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>
                {selectedIsCorrect
                  ? activeScenario.interviewAnswer
                  : `Not quite. ${activeScenario.memoryCue}`}
              </span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose a threshold policy first, then inspect which objects are still missed.</span>
            </div>
          )}

          <div className="missed-panel">
            <span>Missed privacy objects</span>
            {previewSnapshot.missedObjects.length > 0 ? (
              <ul>
                {previewSnapshot.missedObjects.map((missedObject) => (
                  <li key={missedObject}>{missedObject}</li>
                ))}
              </ul>
            ) : (
              <strong>None at this operating point</strong>
            )}
          </div>

          <div className="formula-strip">
            <code>precision = TP / (TP + FP)</code>
            <code>recall = TP / (TP + FN)</code>
            <code>mAP = ranking quality across thresholds</code>
          </div>

          <button
            className="secondary-action"
            data-action="load-evaluation-view"
            onClick={onLoadEvaluationView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function FeedbackLoopLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseAction,
  onLoadFeedbackView,
}: {
  scenarios: FeedbackLoopScenario[];
  activeScenario: FeedbackLoopScenario;
  answers: Record<FeedbackLoopScenarioId, FeedbackLoopActionId | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: FeedbackLoopScenarioId) => void;
  onChooseAction: (scenarioId: FeedbackLoopScenarioId, actionId: FeedbackLoopActionId) => void;
  onLoadFeedbackView: () => void;
}) {
  const selectedActionId = answers[activeScenario.id];
  const selectedChoice = activeScenario.choices.find((choice) => choice.id === selectedActionId);
  const selectedIsCorrect = selectedActionId === activeScenario.bestAction;

  return (
    <section className="feedback-lab" aria-label="Hands-on feedback loop lab" data-testid="feedback-loop-lab">
      <div className="feedback-lab-header">
        <div>
          <div className="section-label">
            <SlidersHorizontal size={16} />
            Feedback loop lab
          </div>
          <h2>Turn evaluation failures into the next ML loop</h2>
          <p>
            Read the production signal, choose the next improvement action, and connect the
            action back to data, training, release gates, and monitoring.
          </p>
        </div>
        <div className="mission-progress" aria-label="Feedback loop progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>closed loops</span>
        </div>
      </div>

      <div className="feedback-layout">
        <div className="feedback-tabs" role="tablist" aria-label="Feedback loop cases">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestAction;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "feedback-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-feedback-scenario-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>{scenario.stage}</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="feedback-case">
          <div className="feedback-copy">
            <span>{activeScenario.productSignal}</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="feedback-evidence-grid" aria-label="Feedback evidence">
            {activeScenario.evidence.map((item) => (
              <div className="feedback-evidence-card" key={item.label}>
                <span>{item.label}</span>
                <strong>{item.value}</strong>
                <small>{item.meaning}</small>
              </div>
            ))}
          </div>

          <div className="feedback-choice-grid" aria-label="Choose feedback loop action">
            {activeScenario.choices.map((choice) => {
              const isSelected = selectedActionId === choice.id;
              const isCorrect = choice.id === activeScenario.bestAction;
              const hasAnswered = Boolean(selectedActionId);
              const className = [
                "feedback-choice",
                isSelected ? "selected" : "",
                hasAnswered && isCorrect ? "correct" : "",
                hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-feedback-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseAction(activeScenario.id, choice.id)}
                  type="button"
                >
                  <span>{choice.cue}</span>
                  <strong>{choice.label}</strong>
                  <small>{choice.feedback}</small>
                </button>
              );
            })}
          </div>
        </div>

        <div className="feedback-panel">
          <div className="feedback-loop-steps" aria-label="Closed loop plan">
            <span>Closed-loop plan</span>
            <ol>
              {activeScenario.loopPlan.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </div>

          {selectedActionId ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice?.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose the next loop action. A metric becomes useful only when it changes the next dataset, model, or release gate.</span>
            </div>
          )}

          <div className="feedback-memory">
            <span>Memory cue</span>
            <strong>{activeScenario.memoryCue}</strong>
          </div>

          <div className="interview-box compact">
            <strong>Interview answer</strong>
            <span>
              {selectedIsCorrect
                ? activeScenario.interviewAnswer
                : "Name the failure, convert it into labeled evidence, then define the metric that must improve before release."}
            </span>
          </div>

          <button
            className="secondary-action"
            data-action="load-feedback-view"
            onClick={onLoadFeedbackView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function CapstoneLab({
  scenarios,
  activeScenario,
  answers,
  completed,
  total,
  onSelectScenario,
  onChooseAnswer,
  onLoadCapstoneView,
}: {
  scenarios: CapstoneScenario[];
  activeScenario: CapstoneScenario;
  answers: Record<CapstoneScenarioId, CapstoneChoiceId | undefined>;
  completed: number;
  total: number;
  onSelectScenario: (scenarioId: CapstoneScenarioId) => void;
  onChooseAnswer: (scenarioId: CapstoneScenarioId, choiceId: CapstoneChoiceId) => void;
  onLoadCapstoneView: () => void;
}) {
  const selectedChoiceId = answers[activeScenario.id];
  const selectedChoice = activeScenario.choices.find((choice) => choice.id === selectedChoiceId);
  const selectedIsCorrect = selectedChoiceId === activeScenario.bestChoice;

  return (
    <section className="capstone-lab" aria-label="Blurring system capstone lab" data-testid="capstone-lab">
      <div className="capstone-lab-header">
        <div>
          <div className="section-label">
            <Target size={16} />
            Capstone lab
          </div>
          <h2>Prove you can explain the whole blurring system</h2>
          <p>
            Practice the final interview and portfolio story: problem framing, architecture,
            evaluation, and GitHub evidence.
          </p>
        </div>
        <div className="mission-progress" aria-label="Capstone progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>story checks</span>
        </div>
      </div>

      <div className="capstone-layout">
        <div className="capstone-tabs" role="tablist" aria-label="Capstone scenarios">
          {scenarios.map((scenario) => {
            const answer = answers[scenario.id];
            const complete = answer === scenario.bestChoice;

            return (
              <button
                aria-selected={activeScenario.id === scenario.id}
                className={[
                  "capstone-tab",
                  activeScenario.id === scenario.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-capstone-scenario-id={scenario.id}
                key={scenario.id}
                onClick={() => onSelectScenario(scenario.id)}
                role="tab"
                type="button"
              >
                <span>{scenario.stage}</span>
                <strong>{scenario.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="capstone-case">
          <div className="capstone-copy">
            <span>{activeScenario.memoryCue}</span>
            <h3>{activeScenario.title}</h3>
            <p>{activeScenario.prompt}</p>
          </div>

          <div className="capstone-answer-shape" aria-label="Answer shape">
            <span>Answer shape</span>
            <ol>
              {activeScenario.answerShape.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </div>

          <div className="capstone-choice-grid" aria-label="Choose strongest capstone answer">
            {activeScenario.choices.map((choice) => {
              const isSelected = selectedChoiceId === choice.id;
              const isCorrect = choice.id === activeScenario.bestChoice;
              const hasAnswered = Boolean(selectedChoiceId);
              const className = [
                "capstone-choice",
                isSelected ? "selected" : "",
                hasAnswered && isCorrect ? "correct" : "",
                hasAnswered && isSelected && !isCorrect ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-capstone-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseAnswer(activeScenario.id, choice.id)}
                  type="button"
                >
                  <span>{choice.cue}</span>
                  <strong>{choice.label}</strong>
                  <small>{choice.feedback}</small>
                </button>
              );
            })}
          </div>
        </div>

        <div className="capstone-panel">
          {selectedChoiceId ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice?.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>Choose the answer that would survive an interview follow-up question.</span>
            </div>
          )}

          <div className="interview-box compact">
            <strong>Capstone answer</strong>
            <span>
              {selectedIsCorrect
                ? activeScenario.interviewAnswer
                : "Anchor the answer in product risk, output shape, concrete pipeline stages, and evaluation evidence."}
            </span>
          </div>

          <div className="capstone-artifact">
            <span>Portfolio artifact</span>
            <strong>{activeScenario.portfolioArtifact}</strong>
          </div>

          <button
            className="secondary-action"
            data-action="load-capstone-view"
            onClick={onLoadCapstoneView}
            type="button"
          >
            {activeScenario.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function RecallDrill({
  prompts,
  activePrompt,
  answers,
  completed,
  total,
  onSelectPrompt,
  onChooseAnswer,
  onLoadRecallView,
}: {
  prompts: RecallPrompt[];
  activePrompt: RecallPrompt;
  answers: Record<RecallPromptId, string | undefined>;
  completed: number;
  total: number;
  onSelectPrompt: (promptId: RecallPromptId) => void;
  onChooseAnswer: (promptId: RecallPromptId, answerId: string) => void;
  onLoadRecallView: () => void;
}) {
  const selectedAnswerId = answers[activePrompt.id];
  const selectedChoice = activePrompt.choices.find((choice) => choice.id === selectedAnswerId);
  const selectedIsCorrect = Boolean(selectedChoice?.correct);

  return (
    <section className="recall-lab" aria-label="Interview recall drill" data-testid="recall-drill-lab">
      <div className="recall-lab-header">
        <div>
          <div className="section-label">
            <BookOpen size={16} />
            Recall drill
          </div>
          <h2>Make the ML concepts stick</h2>
          <p>
            Interview-ready answers connect the product constraint, the ML mechanism, and the
            simulator evidence.
          </p>
        </div>
        <div className="mission-progress" aria-label="Recall drill progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>locked in</span>
        </div>
      </div>

      <div className="recall-layout">
        <div className="recall-prompts" role="tablist" aria-label="Recall prompts">
          {prompts.map((prompt) => {
            const answerId = answers[prompt.id];
            const complete = prompt.choices.some((choice) => choice.id === answerId && choice.correct);

            return (
              <button
                aria-selected={activePrompt.id === prompt.id}
                className={[
                  "recall-prompt-tab",
                  activePrompt.id === prompt.id ? "active" : "",
                  complete ? "complete" : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                data-recall-prompt-id={prompt.id}
                key={prompt.id}
                onClick={() => onSelectPrompt(prompt.id)}
                role="tab"
                type="button"
              >
                <span>{prompt.stage}</span>
                <strong>{prompt.title}</strong>
              </button>
            );
          })}
        </div>

        <div className="recall-case">
          <div className="recall-copy">
            <span>{activePrompt.stage}</span>
            <h3>{activePrompt.title}</h3>
            <p>{activePrompt.interviewerPrompt}</p>
          </div>

          <div className="recall-answer-frame" aria-label="Interview answer shape">
            {activePrompt.answerShape.map((step, index) => (
              <div className="recall-answer-step" key={step}>
                <span>{index + 1}</span>
                <strong>{step}</strong>
              </div>
            ))}
          </div>

          <div className="recall-choice-grid" aria-label="Choose the strongest recall answer">
            {activePrompt.choices.map((choice) => {
              const isSelected = selectedAnswerId === choice.id;
              const hasAnswered = Boolean(selectedAnswerId);
              const className = [
                "recall-choice",
                isSelected ? "selected" : "",
                hasAnswered && choice.correct ? "correct" : "",
                hasAnswered && isSelected && !choice.correct ? "incorrect" : "",
              ]
                .filter(Boolean)
                .join(" ");

              return (
                <button
                  className={className}
                  data-recall-choice-id={choice.id}
                  key={choice.id}
                  onClick={() => onChooseAnswer(activePrompt.id, choice.id)}
                  type="button"
                >
                  {choice.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="recall-feedback">
          {selectedChoice ? (
            <div className={selectedIsCorrect ? "practice-feedback correct" : "practice-feedback incorrect"}>
              {selectedIsCorrect ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
              <span>{selectedChoice.feedback}</span>
            </div>
          ) : (
            <div className="mission-prompt">
              <BookOpen size={17} />
              <span>The strongest claim links the ML concept to privacy risk and detector behavior.</span>
            </div>
          )}

          <div className="memory-cue">
            <CheckCircle2 size={17} />
            <span>{activePrompt.memoryCue}</span>
          </div>

          <div className="interview-box">
            <strong>Interview framing</strong>
            <span>{activePrompt.answerShape.join(" -> ")}</span>
          </div>

          <button
            className="secondary-action"
            data-action="load-recall-view"
            onClick={onLoadRecallView}
            type="button"
          >
            {activePrompt.simulatorLabel}
          </button>
        </div>
      </div>
    </section>
  );
}

function LongTermMasteryLab({
  activePrompt,
  record,
  completed,
  total,
  onUpdateNote,
  onToggleCheck,
  onRate,
  onReset,
  onLoadRecallView,
}: {
  activePrompt: RecallPrompt;
  record: MasteryRecord;
  completed: number;
  total: number;
  onUpdateNote: (promptId: RecallPromptId, note: string) => void;
  onToggleCheck: (promptId: RecallPromptId, check: string) => void;
  onRate: (promptId: RecallPromptId, rating: MasteryRating) => void;
  onReset: (promptId: RecallPromptId) => void;
  onLoadRecallView: () => void;
}) {
  const checkedCount = activePrompt.masteryChecks.filter((check) => record.checked.includes(check)).length;
  const noteReady = record.note.trim().length >= 40;
  const rubricReady = checkedCount === activePrompt.masteryChecks.length;
  const isLongTermReady = noteReady && rubricReady && record.rating === "solid";

  return (
    <section className="mastery-lab" aria-label="Two-year mastery loop" data-testid="long-term-mastery-lab">
      <div className="mastery-lab-header">
        <div>
          <div className="section-label">
            <Target size={16} />
            Two-year mastery loop
          </div>
          <h2>Turn one concept into an answer you can reuse</h2>
          <p>
            The goal is not to recognize the right answer today. The goal is to rebuild the
            reasoning later in an interview or a new project.
          </p>
        </div>
        <div className="mission-progress" aria-label="Long-term mastery progress">
          <strong>
            {completed}/{total}
          </strong>
          <span>concepts ready</span>
        </div>
      </div>

      <div className="mastery-contract" aria-label="Mastery outcome and pass rule">
        <div>
          <span>What you gain</span>
          <strong>A reusable interview explanation, not a memorized sentence.</strong>
        </div>
        <div>
          <span>Pass rule</span>
          <strong>Write it from memory, check every must-say point, then rate recall solid.</strong>
        </div>
        <div>
          <span>Why it lasts</span>
          <strong>Transfer proves you can use the idea outside this exact blurring example.</strong>
        </div>
      </div>

      <div className="mastery-layout">
        <div className="mastery-cycle" aria-label="Durable learning cycle">
          <div>
            <span>1</span>
            <strong>Write from memory</strong>
            <p>Start before looking at the polished explanation.</p>
          </div>
          <div>
            <span>2</span>
            <strong>Check must-say points</strong>
            <p>Mark the reasoning pieces your answer actually contains.</p>
          </div>
          <div>
            <span>3</span>
            <strong>Prove transfer</strong>
            <p>Use the same idea in another product or domain.</p>
          </div>
          <div>
            <span>4</span>
            <strong>Schedule review</strong>
            <p>Return after forgetting starts, then rebuild again.</p>
          </div>
        </div>

        <div className="mastery-work">
          <div className="mastery-copy">
            <span>{activePrompt.stage}</span>
            <h3>{activePrompt.title}</h3>
            <p>{activePrompt.durableMemory}</p>
          </div>

          <div className="mastery-current-task">
            <span>Current task</span>
            <strong>{activePrompt.interviewerPrompt}</strong>
          </div>

          <label className="mastery-note">
            <span>1. Write your answer from memory</span>
            <textarea
              data-testid="mastery-note"
              onChange={(event) => onUpdateNote(activePrompt.id, event.currentTarget.value)}
              placeholder="Write the answer you would say out loud. Include the product constraint, the ML mechanism, and the evidence from the blurring system."
              value={record.note}
            />
          </label>

          <div className="transfer-card">
            <span>3. Transfer challenge</span>
            <p>{activePrompt.transferPrompt}</p>
          </div>
        </div>

        <div className="mastery-rubric">
          <div className="mastery-rubric-heading">
            <span>2. Must-say checklist</span>
            <strong>Only check a box if your written answer actually says it.</strong>
          </div>

          <div className="mastery-checks" aria-label="Mastery checklist">
            {activePrompt.masteryChecks.map((check) => (
              <label className="mastery-check" key={check}>
                <input
                  checked={record.checked.includes(check)}
                  onChange={() => onToggleCheck(activePrompt.id, check)}
                  type="checkbox"
                />
                <span>{check}</span>
              </label>
            ))}
          </div>

          <div className="mastery-status-grid">
            <div className={noteReady ? "mastery-status ready" : "mastery-status"}>
              <span>Your explanation</span>
              <strong>{noteReady ? "has enough detail" : "needs detail"}</strong>
            </div>
            <div className={rubricReady ? "mastery-status ready" : "mastery-status"}>
              <span>Must-say points</span>
              <strong>
                {checkedCount}/{activePrompt.masteryChecks.length}
              </strong>
            </div>
            <div className={isLongTermReady ? "mastery-status ready" : "mastery-status"}>
              <span>Recall confidence</span>
              <strong>{record.rating ?? "not rated"}</strong>
            </div>
          </div>

          <div className="mastery-rating-heading">
            <span>4. Rate recall honestly</span>
            <strong>Choose solid only if you could explain it again tomorrow without notes.</strong>
          </div>

          <div className="mastery-rating" aria-label="Rate recall strength">
            {(["again", "hard", "solid"] as MasteryRating[]).map((rating) => (
              <button
                className={record.rating === rating ? "selected" : ""}
                data-mastery-rating={rating}
                key={rating}
                onClick={() => onRate(activePrompt.id, rating)}
                type="button"
              >
                <strong>{rating}</strong>
                <span>
                  {rating === "again"
                    ? "I could not rebuild it yet"
                    : rating === "hard"
                      ? "I got there with effort"
                      : "I can use it tomorrow"}
                </span>
              </button>
            ))}
          </div>

          <div className="review-plan">
            <span>Spaced review plan</span>
            <strong>{getReviewPlan(record)}</strong>
            {record.updatedAt ? <small>Reviews logged: {record.reviews}</small> : null}
          </div>

          <div className="mastery-actions">
            <button
              className="secondary-action"
              data-action="load-mastery-view"
              onClick={onLoadRecallView}
              type="button"
            >
              Load simulator evidence
            </button>

            <button
              className="secondary-action"
              data-action="reset-mastery-record"
              onClick={() => onReset(activePrompt.id)}
              type="button"
            >
              Reset concept record
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}

function MetricCardCompact({ label, value }: { label: string; value: string }) {
  return (
    <div className="eval-metric-card">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function PracticeLab({
  challenge,
  response,
  status,
  onChoose,
  onStart,
  onCheck,
}: {
  challenge: PracticeChallenge;
  response: PracticeResponse;
  status: {
    mode: DetectorMode;
    step: PipelineStep;
    confidence: string;
    candidates: number;
    falseNegative: number;
    reports: number;
  };
  onChoose: (choiceId: string) => void;
  onStart: (settings: DemoSettings) => void;
  onCheck: () => void;
}) {
  return (
    <div className="practice-card">
      <div className="practice-heading">
        <div>
          <strong>Practice lab</strong>
          <h3>{challenge.title}</h3>
        </div>
        <span>{challenge.kind === "choice" ? "Decision" : "Simulator"}</span>
      </div>
      <p>{challenge.prompt}</p>

      {challenge.kind === "choice" ? (
        <ChoicePractice challenge={challenge} onChoose={onChoose} response={response} />
      ) : (
        <SimulatorPracticePanel
          challenge={challenge}
          onCheck={onCheck}
          onStart={onStart}
          response={response}
          status={status}
        />
      )}

      <div className="memory-cue">
        <CheckCircle2 size={16} />
        <span>{challenge.memoryCue}</span>
      </div>
    </div>
  );
}

function ChoicePractice({
  challenge,
  response,
  onChoose,
}: {
  challenge: ChoicePractice;
  response: PracticeResponse;
  onChoose: (choiceId: string) => void;
}) {
  const selectedChoice = challenge.choices.find((choice) => choice.id === response.choiceId);

  return (
    <>
      <div className="practice-options">
        {challenge.choices.map((choice) => {
          const revealed = Boolean(response.choiceId);
          const isSelected = response.choiceId === choice.id;
          const className = [
            "practice-choice",
            isSelected ? "selected" : "",
            revealed && choice.correct ? "correct" : "",
            revealed && isSelected && !choice.correct ? "incorrect" : "",
          ]
            .filter(Boolean)
            .join(" ");

          return (
            <button className={className} key={choice.id} onClick={() => onChoose(choice.id)} type="button">
              {choice.label}
            </button>
          );
        })}
      </div>
      {selectedChoice && (
        <div className={selectedChoice.correct ? "practice-feedback correct" : "practice-feedback incorrect"}>
          {selectedChoice.correct ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
          <span>{selectedChoice.feedback}</span>
        </div>
      )}
    </>
  );
}

function SimulatorPracticePanel({
  challenge,
  response,
  status,
  onStart,
  onCheck,
}: {
  challenge: SimulatorPractice;
  response: PracticeResponse;
  status: {
    mode: DetectorMode;
    step: PipelineStep;
    confidence: string;
    candidates: number;
    falseNegative: number;
    reports: number;
  };
  onStart: (settings: DemoSettings) => void;
  onCheck: () => void;
}) {
  return (
    <div className="practice-simulator">
      <div className="practice-goal">
        <strong>Goal</strong>
        <span>{challenge.goal}</span>
      </div>
      <div className="practice-stats" aria-label="Current practice state">
        <span>
          Mode <strong>{status.mode}</strong>
        </span>
        <span>
          Step <strong>{status.step}</strong>
        </span>
        <span>
          Confidence <strong>{status.confidence}</strong>
        </span>
        <span>
          Candidates <strong>{status.candidates}</strong>
        </span>
        <span>
          FN <strong>{status.falseNegative}</strong>
        </span>
        <span>
          Reports <strong>{status.reports}</strong>
        </span>
      </div>
      <div className="practice-actions">
        <button className="secondary-action" onClick={() => onStart(challenge.startSettings)} type="button">
          {challenge.startLabel}
        </button>
        <button className="demo-button" onClick={onCheck} type="button">
          Check my setup
        </button>
      </div>
      {response.checked && (
        <div className={response.passed ? "practice-feedback correct" : "practice-feedback incorrect"}>
          {response.passed ? <CheckCircle2 size={17} /> : <AlertTriangle size={17} />}
          <span>{response.passed ? challenge.success : challenge.hint}</span>
        </div>
      )}
    </div>
  );
}

function GuidedDemo({
  demo,
  onRun,
}: {
  demo: (typeof guidedDemos)[TopicId];
  onRun: () => void;
}) {
  return (
    <div className="guided-demo">
      <div>
        <strong>Guided demo</strong>
        <h3>{demo.title}</h3>
        <p>{demo.intent}</p>
      </div>
      <ul>
        {demo.watch.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
      <button className="demo-button" onClick={onRun} type="button">
        Run this view
      </button>
    </div>
  );
}

function LearningSpine({
  activeTopic,
  onSelectTopic,
}: {
  activeTopic: TopicId;
  onSelectTopic: (topic: TopicId) => void;
}) {
  return (
    <section className="learning-spine" aria-label="ML learning path for the blurring system">
      <div className="spine-heading">
        <div className="section-label">
          <BookOpen size={16} />
          Learning spine
        </div>
        <h2>How this blurring system maps to ML concepts</h2>
      </div>
      <div className="spine-grid">
        {learningSpine.map((item) => (
          <button
            className={activeTopic === item.id ? "spine-item active" : "spine-item"}
            key={item.id}
            onClick={() => onSelectTopic(item.id)}
            type="button"
          >
            <strong>{item.label}</strong>
            <span>{item.summary}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

type InspectorProps = {
  mode: DetectorMode;
  setMode: (mode: DetectorMode) => void;
  confidenceThreshold: number;
  setConfidenceThreshold: (value: number) => void;
  iouThreshold: number;
  setIouThreshold: (value: number) => void;
  blurRadius: number;
  setBlurRadius: (value: number) => void;
  blurPadding: number;
  setBlurPadding: (value: number) => void;
  blurMethod: BlurMethod;
  setBlurMethod: (method: BlurMethod) => void;
  visibleCandidates: Detection[];
  finalDetections: Detection[];
  metrics: ReturnType<typeof scoreDetections>;
  reportedIds: string[];
  addReport: (id: string) => void;
  resetReports: () => void;
};

function InspectorPanel({
  mode,
  setMode,
  confidenceThreshold,
  setConfidenceThreshold,
  iouThreshold,
  setIouThreshold,
  blurRadius,
  setBlurRadius,
  blurPadding,
  setBlurPadding,
  blurMethod,
  setBlurMethod,
  visibleCandidates,
  finalDetections,
  metrics,
  reportedIds,
  addReport,
  resetReports,
}: InspectorProps) {
  return (
    <aside className="inspector" aria-label="Detector controls">
      <div className="inspector-title">
        <SlidersHorizontal size={19} />
        <h2>Controls</h2>
      </div>

      <div className="control-group">
        <span className="control-label">Detector architecture</span>
        <ModeToggle mode={mode} setMode={setMode} compact />
      </div>

      <SliderControl
        label="Confidence threshold"
        max={0.95}
        min={0.2}
        onChange={setConfidenceThreshold}
        step={0.01}
        value={confidenceThreshold}
        valueText={formatPercent(confidenceThreshold)}
      />
      <SliderControl
        label="NMS IoU threshold"
        max={0.8}
        min={0.1}
        onChange={setIouThreshold}
        step={0.01}
        value={iouThreshold}
        valueText={formatPercent(iouThreshold)}
      />
      <SliderControl
        label="Blur radius"
        max={28}
        min={3}
        onChange={setBlurRadius}
        step={1}
        value={blurRadius}
        valueText={`${blurRadius}px`}
      />
      <SliderControl
        label="Box padding"
        max={30}
        min={0}
        onChange={setBlurPadding}
        step={1}
        value={blurPadding}
        valueText={`${blurPadding}px`}
      />

      <div className="control-group">
        <span className="control-label">Privacy filter</span>
        <div className="method-grid">
          {(["gaussian", "pixelate", "block"] as BlurMethod[]).map((method) => (
            <button
              className={blurMethod === method ? "method active" : "method"}
              key={method}
              onClick={() => setBlurMethod(method)}
              type="button"
            >
              {method}
            </button>
          ))}
        </div>
      </div>

      <div className="inspection-summary">
        <div>
          <span>Candidates</span>
          <strong>{visibleCandidates.length}</strong>
        </div>
        <div>
          <span>After NMS</span>
          <strong>{finalDetections.length}</strong>
        </div>
        <div>
          <span>FP / FN</span>
          <strong>
            {metrics.falsePositive} / {metrics.falseNegative}
          </strong>
        </div>
      </div>

      <div className="report-panel">
        <div className="report-heading">
          <AlertTriangle size={17} />
          <span>User report loop</span>
        </div>
        <p>Reports act like production feedback: they can force a privacy box today and later feed retraining.</p>
        <div className="report-actions">
          {reportCorrections.map((correction) => (
            <button
              disabled={reportedIds.includes(correction.id)}
              key={correction.id}
              onClick={() => addReport(correction.id)}
              type="button"
            >
              Add {classLabels[correction.label].toLowerCase()}
            </button>
          ))}
        </div>
        {reportedIds.length > 0 && (
          <button className="text-button" onClick={resetReports} type="button">
            Clear reports
          </button>
        )}
      </div>
    </aside>
  );
}

function ModeToggle({
  mode,
  setMode,
  compact = false,
}: {
  mode: DetectorMode;
  setMode: (mode: DetectorMode) => void;
  compact?: boolean;
}) {
  return (
    <div className={compact ? "mode-toggle compact" : "mode-toggle"} role="group" aria-label="Detector mode">
      {(["two-stage", "one-stage"] as DetectorMode[]).map((candidateMode) => (
        <button
          className={mode === candidateMode ? "active" : ""}
          key={candidateMode}
          onClick={() => setMode(candidateMode)}
          type="button"
        >
          {candidateMode === "two-stage" ? <GitBranch size={16} /> : <Zap size={16} />}
          {candidateMode}
        </button>
      ))}
    </div>
  );
}

function SliderControl({
  label,
  min,
  max,
  step,
  value,
  valueText,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  valueText: string;
  onChange: (value: number) => void;
}) {
  return (
    <label className="slider-control">
      <span>
        <span>{label}</span>
        <strong>{valueText}</strong>
      </span>
      <input
        max={max}
        min={min}
        onChange={(event) => onChange(Number(event.target.value))}
        step={step}
        type="range"
        value={value}
      />
    </label>
  );
}

function MetricPill({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric-pill">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MathCard({
  title,
  formula,
  body,
  value,
}: {
  title: string;
  formula: string;
  body: string;
  value: string;
}) {
  return (
    <article className="math-card">
      <span>{value}</span>
      <h3>{title}</h3>
      <code>{formula}</code>
      <p>{body}</p>
    </article>
  );
}

function DetectorComparison({ activeMode }: { activeMode: DetectorMode }) {
  return (
    <article className="comparison-panel">
      <div className="section-label">
        <Gauge size={16} />
        Detector tradeoff
      </div>
      <h2>One-stage vs two-stage</h2>
      <div className="comparison-columns">
        <ComparisonColumn
          active={activeMode === "two-stage"}
          icon={GitBranch}
          title="Two-stage"
          stat="Accurate, slower"
          lines={[
            "RPN proposes object-like regions from convolutional feature maps.",
            "Classifier/refiner labels each proposal and tightens the box.",
            "Useful when small objects are costly to miss.",
          ]}
        />
        <ComparisonColumn
          active={activeMode === "one-stage"}
          icon={Zap}
          title="One-stage"
          stat="Fast, dense"
          lines={[
            "Grid cells or anchors predict boxes directly from shared features.",
            "Class scores and box offsets arrive in one forward pass.",
            "Useful when speed or scale dominates.",
          ]}
        />
      </div>
    </article>
  );
}

function ComparisonColumn({
  active,
  icon: Icon,
  title,
  stat,
  lines,
}: {
  active: boolean;
  icon: IconComponent;
  title: string;
  stat: string;
  lines: string[];
}) {
  return (
    <div className={active ? "comparison-column active" : "comparison-column"}>
      <div className="comparison-title">
        <Icon size={19} />
        <div>
          <h3>{title}</h3>
          <span>{stat}</span>
        </div>
      </div>
      <ul>
        {lines.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </div>
  );
}

function DataPrepFlow() {
  const steps = [
    ["Collect", "Street images sampled across geography, weather, camera angle, and time."],
    ["Annotate", "Draw tight boxes for every visible face and plate, including tiny objects."],
    ["Split", "Keep train, validation, and test sets separate before threshold tuning."],
    ["Train", "Optimize classification and box-regression losses."],
    ["Evaluate", "Measure precision, recall, mAP, latency, and miss categories."],
    ["Improve", "Use user reports and audits to find blind spots."],
  ];

  return (
    <article className="data-panel">
      <div className="section-label">
        <Database size={16} />
        Data preparation
      </div>
      <h2>Offline training and QA loop</h2>
      <ol className="data-flow">
        {steps.map(([label, description]) => (
          <li key={label}>
            <strong>{label}</strong>
            <span>{description}</span>
          </li>
        ))}
      </ol>
    </article>
  );
}

function ModelDevelopmentMap() {
  const blocks = [
    {
      label: "Backbone",
      title: "Convolutional layers",
      text: "Learn local visual features while preserving where those features appear.",
    },
    {
      label: "Feature maps",
      title: "Spatial evidence",
      text: "Higher-level maps encode faces, plate text, vehicle edges, and context.",
    },
    {
      label: "Detector heads",
      title: "Class + box",
      text: "Predict class probabilities and coordinate offsets for each candidate.",
    },
    {
      label: "Post-process",
      title: "Threshold + NMS",
      text: "Filter weak predictions and remove duplicate boxes before blurring.",
    },
  ];

  return (
    <article className="model-panel">
      <div className="section-label">
        <Layers size={16} />
        Model development
      </div>
      <h2>From pixels to privacy boxes</h2>
      <div className="model-flow">
        {blocks.map((block) => (
          <div className="model-block" key={block.label}>
            <span>{block.label}</span>
            <strong>{block.title}</strong>
            <p>{block.text}</p>
          </div>
        ))}
      </div>
    </article>
  );
}

function EvaluationPanel() {
  const rows = [
    ["Recall", "How many real faces and plates were found?", "Privacy risk lives here."],
    ["Precision", "How many blurred boxes were truly private objects?", "Controls over-blurring."],
    ["mAP", "How well does the detector rank and localize boxes across thresholds?", "Good model comparison metric."],
    ["Slice analysis", "Where does the model miss objects?", "Finds night, distance, angle, and geography failures."],
  ];

  return (
    <article className="evaluation-panel">
      <div className="section-label">
        <CheckCircle2 size={16} />
        Training and evaluation
      </div>
      <h2>What you would defend in an interview</h2>
      <div className="eval-table">
        {rows.map(([metric, question, why]) => (
          <div className="eval-row" key={metric}>
            <strong>{metric}</strong>
            <span>{question}</span>
            <em>{why}</em>
          </div>
        ))}
      </div>
    </article>
  );
}

function evaluatePractice(checkId: PracticeCheckId, snapshot: PracticeSnapshot) {
  if (checkId === "rpn-proposals") {
    return (
      snapshot.mode === "two-stage" &&
      snapshot.step === "detector" &&
      snapshot.confidenceThreshold <= 0.4 &&
      snapshot.visibleCandidates.length >= 7
    );
  }

  if (checkId === "one-stage-miss") {
    return (
      snapshot.mode === "one-stage" &&
      snapshot.step === "nms" &&
      snapshot.showTruth &&
      snapshot.confidenceThreshold >= 0.55 &&
      snapshot.metrics.falseNegative > 0
    );
  }

  if (checkId === "recover-recall") {
    return (
      snapshot.mode === "one-stage" &&
      snapshot.step === "nms" &&
      snapshot.showTruth &&
      snapshot.metrics.falseNegative === 0
    );
  }

  return (
    snapshot.step === "blur" &&
    snapshot.reportedIds.length > 0 &&
    snapshot.finalDetections.some((detection) => detection.source === "report")
  );
}

function evaluateModelLabSequence(sequence: ModelBlockId[], expected: ModelBlockId[]): ModelLabResult {
  for (let index = 0; index < sequence.length; index += 1) {
    if (sequence[index] !== expected[index]) {
      return {
        aligned: index,
        total: expected.length,
        isComplete: sequence.length >= expected.length,
        isCorrect: false,
        firstMismatch: {
          expected: expected[index],
          actual: sequence[index],
        },
        nextExpected: expected[index],
      };
    }
  }

  const isCorrect = sequence.length === expected.length;

  return {
    aligned: Math.min(sequence.length, expected.length),
    total: expected.length,
    isComplete: sequence.length >= expected.length,
    isCorrect,
    nextExpected: isCorrect ? undefined : expected[sequence.length],
  };
}

function getEvaluationOption(scenario: EvaluationScenario, optionId: EvaluationChoiceId) {
  return scenario.options.find((option) => option.id === optionId) ?? scenario.options[0];
}

function buildEvaluationSnapshot(
  scenario: EvaluationScenario,
  option: EvaluationOption,
): EvaluationSnapshot {
  const visibleCandidates = candidateDetections[scenario.mode].filter(
    (candidate) => candidate.score >= option.threshold,
  );
  const finalDetections = nonMaxSuppression(visibleCandidates, option.iouThreshold);
  const metrics = scoreDetections(finalDetections);
  const matchedTruthIds = new Set(metrics.matches.map((match) => match.truthId));
  const missedObjects = truthObjects
    .filter((truthObject) => !matchedTruthIds.has(truthObject.id))
    .map((truthObject) => formatTruthObject(truthObject.id));

  return {
    option,
    visibleCandidates,
    finalDetections,
    metrics,
    missedObjects,
  };
}

function formatTruthObject(truthId: string) {
  if (truthId === "truth-face-near") {
    return "Near face";
  }
  if (truthId === "truth-face-far") {
    return "Far tiny face";
  }
  if (truthId === "truth-plate-left") {
    return "Left license plate";
  }
  if (truthId === "truth-plate-right") {
    return "Right license plate";
  }
  return truthId;
}

function canvasStatus(
  step: PipelineStep,
  mode: DetectorMode,
  candidates: number,
  finalBoxes: number,
) {
  if (step === "input") {
    return "Raw input image before any ML model or privacy filter touches it.";
  }
  if (step === "detector") {
    return `${mode} detector produced ${candidates} candidate boxes above the confidence threshold.`;
  }
  if (step === "nms") {
    return `Non-max suppression kept ${finalBoxes} boxes after duplicate removal.`;
  }
  return `The renderer expands each kept box and applies the selected blur before display.`;
}

function formatPercent(value: number) {
  return `${Math.round(value * 100)}%`;
}

function formatCocoBox(box: Box) {
  return `[${Math.round(box.x)}, ${Math.round(box.y)}, ${Math.round(box.w)}, ${Math.round(box.h)}]`;
}

function formatPascalBox(box: Box) {
  return `(${Math.round(box.x)}, ${Math.round(box.y)}) -> (${Math.round(box.x + box.w)}, ${Math.round(
    box.y + box.h,
  )})`;
}

function formatYoloBox(classId: number, box: Box) {
  const centerX = (box.x + box.w / 2) / CANVAS_WIDTH;
  const centerY = (box.y + box.h / 2) / CANVAS_HEIGHT;
  const width = box.w / CANVAS_WIDTH;
  const height = box.h / CANVAS_HEIGHT;

  return `${classId} ${centerX.toFixed(3)} ${centerY.toFixed(3)} ${width.toFixed(3)} ${height.toFixed(3)}`;
}

export default App;
