export const CANVAS_WIDTH = 960;
export const CANVAS_HEIGHT = 540;

export type ObjectClass = "face" | "licensePlate";
export type DetectorMode = "two-stage" | "one-stage";
export type PipelineStep = "input" | "detector" | "nms" | "blur";
export type BlurMethod = "gaussian" | "pixelate" | "block";

export type Box = {
  x: number;
  y: number;
  w: number;
  h: number;
};

export type Detection = {
  id: string;
  label: ObjectClass;
  score: number;
  box: Box;
  source: "rpn" | "classifier" | "grid" | "report";
  note?: string;
};

export type TruthObject = {
  id: string;
  label: ObjectClass;
  box: Box;
};

export type Metrics = {
  truePositive: number;
  falsePositive: number;
  falseNegative: number;
  precision: number;
  recall: number;
  matches: Array<{
    detectionId: string;
    truthId: string;
    iou: number;
  }>;
};

export const classLabels: Record<ObjectClass, string> = {
  face: "Human face",
  licensePlate: "License plate",
};

export const truthObjects: TruthObject[] = [
  {
    id: "truth-face-near",
    label: "face",
    box: { x: 386, y: 196, w: 48, h: 54 },
  },
  {
    id: "truth-face-far",
    label: "face",
    box: { x: 785, y: 178, w: 38, h: 45 },
  },
  {
    id: "truth-plate-left",
    label: "licensePlate",
    box: { x: 198, y: 323, w: 74, h: 24 },
  },
  {
    id: "truth-plate-right",
    label: "licensePlate",
    box: { x: 682, y: 309, w: 94, h: 29 },
  },
];

export const candidateDetections: Record<DetectorMode, Detection[]> = {
  "two-stage": [
    {
      id: "two-face-near-a",
      label: "face",
      score: 0.96,
      box: { x: 383, y: 192, w: 52, h: 58 },
      source: "classifier",
    },
    {
      id: "two-face-near-b",
      label: "face",
      score: 0.81,
      box: { x: 391, y: 201, w: 43, h: 48 },
      source: "rpn",
      note: "duplicate proposal",
    },
    {
      id: "two-face-far-a",
      label: "face",
      score: 0.72,
      box: { x: 781, y: 174, w: 44, h: 49 },
      source: "classifier",
    },
    {
      id: "two-plate-left-a",
      label: "licensePlate",
      score: 0.91,
      box: { x: 193, y: 319, w: 83, h: 30 },
      source: "classifier",
    },
    {
      id: "two-plate-left-b",
      label: "licensePlate",
      score: 0.69,
      box: { x: 204, y: 325, w: 68, h: 23 },
      source: "rpn",
      note: "duplicate proposal",
    },
    {
      id: "two-plate-right-a",
      label: "licensePlate",
      score: 0.94,
      box: { x: 678, y: 305, w: 101, h: 35 },
      source: "classifier",
    },
    {
      id: "two-window-false",
      label: "licensePlate",
      score: 0.37,
      box: { x: 629, y: 160, w: 79, h: 26 },
      source: "rpn",
      note: "false positive",
    },
  ],
  "one-stage": [
    {
      id: "one-face-near-a",
      label: "face",
      score: 0.88,
      box: { x: 379, y: 188, w: 59, h: 66 },
      source: "grid",
    },
    {
      id: "one-face-near-b",
      label: "face",
      score: 0.62,
      box: { x: 396, y: 199, w: 39, h: 52 },
      source: "grid",
      note: "same grid neighborhood",
    },
    {
      id: "one-face-far-a",
      label: "face",
      score: 0.46,
      box: { x: 779, y: 172, w: 48, h: 54 },
      source: "grid",
      note: "small object is harder",
    },
    {
      id: "one-plate-left-a",
      label: "licensePlate",
      score: 0.75,
      box: { x: 187, y: 318, w: 90, h: 33 },
      source: "grid",
    },
    {
      id: "one-plate-right-a",
      label: "licensePlate",
      score: 0.86,
      box: { x: 672, y: 302, w: 110, h: 40 },
      source: "grid",
    },
    {
      id: "one-plate-right-b",
      label: "licensePlate",
      score: 0.51,
      box: { x: 696, y: 310, w: 82, h: 34 },
      source: "grid",
      note: "duplicate anchor",
    },
    {
      id: "one-shop-sign-false",
      label: "licensePlate",
      score: 0.56,
      box: { x: 596, y: 126, w: 119, h: 38 },
      source: "grid",
      note: "rectangular sign",
    },
  ],
};

export const reportCorrections: Detection[] = [
  {
    id: "report-face-far",
    label: "face",
    score: 1,
    box: { x: 781, y: 174, w: 44, h: 52 },
    source: "report",
    note: "user-reported missed face",
  },
  {
    id: "report-plate-left",
    label: "licensePlate",
    score: 1,
    box: { x: 194, y: 319, w: 82, h: 31 },
    source: "report",
    note: "user-reported missed plate",
  },
];

export function area(box: Box): number {
  return Math.max(0, box.w) * Math.max(0, box.h);
}

export function intersection(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  return area({ x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
}

export function iou(a: Box, b: Box): number {
  const overlap = intersection(a, b);
  const union = area(a) + area(b) - overlap;
  return union === 0 ? 0 : overlap / union;
}

export function clampBox(box: Box, width = CANVAS_WIDTH, height = CANVAS_HEIGHT): Box {
  const x = Math.max(0, Math.min(width, box.x));
  const y = Math.max(0, Math.min(height, box.y));
  const right = Math.max(x, Math.min(width, box.x + box.w));
  const bottom = Math.max(y, Math.min(height, box.y + box.h));
  return { x, y, w: right - x, h: bottom - y };
}

export function expandBox(box: Box, padding: number): Box {
  return clampBox({
    x: box.x - padding,
    y: box.y - padding,
    w: box.w + padding * 2,
    h: box.h + padding * 2,
  });
}

export function nonMaxSuppression(detections: Detection[], threshold: number): Detection[] {
  const winners: Detection[] = [];
  const byClass = new Map<ObjectClass, Detection[]>();

  for (const detection of detections) {
    const group = byClass.get(detection.label) ?? [];
    group.push(detection);
    byClass.set(detection.label, group);
  }

  for (const classDetections of byClass.values()) {
    const sorted = [...classDetections].sort((a, b) => b.score - a.score);
    while (sorted.length > 0) {
      const winner = sorted.shift()!;
      winners.push(winner);
      for (let index = sorted.length - 1; index >= 0; index -= 1) {
        if (iou(winner.box, sorted[index].box) > threshold) {
          sorted.splice(index, 1);
        }
      }
    }
  }

  return winners.sort((a, b) => b.score - a.score);
}

export function scoreDetections(
  detections: Detection[],
  truth = truthObjects,
  matchThreshold = 0.5,
): Metrics {
  const matches: Metrics["matches"] = [];
  const matchedTruth = new Set<string>();
  let truePositive = 0;
  let falsePositive = 0;

  for (const detection of [...detections].sort((a, b) => b.score - a.score)) {
    let bestTruth: TruthObject | undefined;
    let bestIou = 0;

    for (const candidateTruth of truth) {
      if (candidateTruth.label !== detection.label || matchedTruth.has(candidateTruth.id)) {
        continue;
      }
      const overlap = iou(detection.box, candidateTruth.box);
      if (overlap > bestIou) {
        bestTruth = candidateTruth;
        bestIou = overlap;
      }
    }

    if (bestTruth && bestIou >= matchThreshold) {
      truePositive += 1;
      matchedTruth.add(bestTruth.id);
      matches.push({
        detectionId: detection.id,
        truthId: bestTruth.id,
        iou: bestIou,
      });
    } else {
      falsePositive += 1;
    }
  }

  const falseNegative = truth.length - matchedTruth.size;
  const precision =
    truePositive + falsePositive === 0 ? 0 : truePositive / (truePositive + falsePositive);
  const recall = truth.length === 0 ? 0 : truePositive / truth.length;

  return {
    truePositive,
    falsePositive,
    falseNegative,
    precision,
    recall,
    matches,
  };
}

export function nearestTruthIou(detection: Detection | undefined): number {
  if (!detection) {
    return 0;
  }

  return truthObjects.reduce((best, truth) => {
    if (truth.label !== detection.label) {
      return best;
    }
    return Math.max(best, iou(detection.box, truth.box));
  }, 0);
}
