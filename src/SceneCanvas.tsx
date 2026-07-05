import { useEffect, useRef } from "react";
import {
  BlurMethod,
  Box,
  CANVAS_HEIGHT,
  CANVAS_WIDTH,
  Detection,
  PipelineStep,
  TruthObject,
  expandBox,
  truthObjects,
} from "./model";

type SceneCanvasProps = {
  step: PipelineStep;
  candidates: Detection[];
  finalDetections: Detection[];
  showTruth: boolean;
  blurRadius: number;
  blurPadding: number;
  blurMethod: BlurMethod;
};

const palette = {
  face: "#009b8f",
  licensePlate: "#2563eb",
  truth: "#16a34a",
  duplicate: "#f59e0b",
  falsePositive: "#dc2626",
  report: "#7c3aed",
};

export function SceneCanvas({
  step,
  candidates,
  finalDetections,
  showTruth,
  blurRadius,
  blurPadding,
  blurMethod,
}: SceneCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }

    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }

    const source = document.createElement("canvas");
    source.width = CANVAS_WIDTH;
    source.height = CANVAS_HEIGHT;
    const sourceContext = source.getContext("2d");
    if (!sourceContext) {
      return;
    }

    drawStreetScene(sourceContext);
    context.clearRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    context.drawImage(source, 0, 0);

    if (step === "blur") {
      for (const detection of finalDetections) {
        applyPrivacyFilter(context, source, expandBox(detection.box, blurPadding), {
          method: blurMethod,
          radius: blurRadius,
        });
      }
      drawBlurLabels(context, finalDetections, blurPadding);
    }

    if (step === "detector") {
      drawGridOverlay(context);
      drawDetections(context, candidates, "candidate");
    }

    if (step === "nms") {
      drawSuppressedHints(context, candidates, finalDetections);
      drawDetections(context, finalDetections, "final");
    }

    if (step === "blur") {
      drawDetections(context, finalDetections, "blurred");
    }

    if (showTruth) {
      drawTruth(context, truthObjects);
    }
  }, [blurMethod, blurPadding, blurRadius, candidates, finalDetections, showTruth, step]);

  return (
    <canvas
      aria-label="Street scene with privacy detections and blur output"
      className="scene-canvas"
      height={CANVAS_HEIGHT}
      ref={canvasRef}
      width={CANVAS_WIDTH}
    />
  );
}

function drawStreetScene(ctx: CanvasRenderingContext2D) {
  ctx.save();
  ctx.fillStyle = "#d8e9f1";
  ctx.fillRect(0, 0, CANVAS_WIDTH, 160);

  ctx.fillStyle = "#edf2f4";
  ctx.fillRect(0, 160, CANVAS_WIDTH, 180);
  ctx.fillStyle = "#8c9390";
  ctx.fillRect(0, 340, CANVAS_WIDTH, 200);

  drawBuildings(ctx);
  drawRoadMarkings(ctx);
  drawParkedCar(ctx, 135, 275, "#334155", "L8X 20Q");
  drawParkedCar(ctx, 610, 252, "#f8fafc", "GSV 842");
  drawPerson(ctx, 410, 246, 1, "#0f766e");
  drawPerson(ctx, 804, 222, 0.72, "#b45309");
  drawTrees(ctx);
  ctx.restore();
}

function drawBuildings(ctx: CanvasRenderingContext2D) {
  const buildings = [
    { x: 30, y: 86, w: 170, h: 130, fill: "#f8fafc", roof: "#64748b" },
    { x: 220, y: 62, w: 190, h: 154, fill: "#e2e8f0", roof: "#475569" },
    { x: 560, y: 78, w: 190, h: 138, fill: "#f1f5f9", roof: "#334155" },
    { x: 770, y: 94, w: 150, h: 122, fill: "#e5e7eb", roof: "#64748b" },
  ];

  for (const building of buildings) {
    ctx.fillStyle = building.fill;
    ctx.fillRect(building.x, building.y, building.w, building.h);
    ctx.fillStyle = building.roof;
    ctx.beginPath();
    ctx.moveTo(building.x - 10, building.y);
    ctx.lineTo(building.x + building.w / 2, building.y - 38);
    ctx.lineTo(building.x + building.w + 10, building.y);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#cbd5e1";
    for (let x = building.x + 24; x < building.x + building.w - 18; x += 52) {
      ctx.fillRect(x, building.y + 35, 30, 34);
    }
  }

  ctx.fillStyle = "#1e293b";
  ctx.font = "bold 21px Inter, Arial, sans-serif";
  ctx.fillText("Corner Market", 588, 149);
}

function drawRoadMarkings(ctx: CanvasRenderingContext2D) {
  ctx.strokeStyle = "#f8fafc";
  ctx.lineWidth = 8;
  ctx.setLineDash([52, 42]);
  ctx.beginPath();
  ctx.moveTo(32, 438);
  ctx.lineTo(930, 438);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#cbd5e1";
  ctx.fillRect(0, 323, CANVAS_WIDTH, 17);
  ctx.fillStyle = "#94a3b8";
  ctx.fillRect(0, 336, CANVAS_WIDTH, 5);
}

function drawParkedCar(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  fill: string,
  plate: string,
) {
  ctx.save();
  ctx.shadowColor = "rgba(15, 23, 42, 0.25)";
  ctx.shadowBlur = 16;
  ctx.shadowOffsetY = 8;
  ctx.fillStyle = fill;
  roundRect(ctx, x, y + 34, 225, 74, 18);
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(x + 42, y + 37);
  ctx.lineTo(x + 78, y);
  ctx.lineTo(x + 156, y);
  ctx.lineTo(x + 194, y + 37);
  ctx.closePath();
  ctx.fill();
  ctx.shadowColor = "transparent";

  ctx.fillStyle = "#94a3b8";
  roundRect(ctx, x + 79, y + 9, 69, 31, 8);
  ctx.fill();
  roundRect(ctx, x + 152, y + 13, 30, 26, 6);
  ctx.fill();

  ctx.fillStyle = "#111827";
  ctx.beginPath();
  ctx.arc(x + 54, y + 105, 21, 0, Math.PI * 2);
  ctx.arc(x + 179, y + 105, 21, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#e5e7eb";
  ctx.beginPath();
  ctx.arc(x + 54, y + 105, 10, 0, Math.PI * 2);
  ctx.arc(x + 179, y + 105, 10, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#fef3c7";
  roundRect(ctx, x + 62, y + 70, 82, 26, 5);
  ctx.fill();
  ctx.fillStyle = "#111827";
  ctx.font = "bold 13px Inter, Arial, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(plate, x + 103, y + 88);
  ctx.restore();
}

function drawPerson(
  ctx: CanvasRenderingContext2D,
  centerX: number,
  baselineY: number,
  scale: number,
  shirt: string,
) {
  ctx.save();
  ctx.translate(centerX, baselineY);
  ctx.scale(scale, scale);

  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(-9, 46);
  ctx.lineTo(-18, 88);
  ctx.moveTo(9, 46);
  ctx.lineTo(18, 88);
  ctx.stroke();

  ctx.fillStyle = shirt;
  roundRect(ctx, -24, 5, 48, 52, 13);
  ctx.fill();

  ctx.strokeStyle = shirt;
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.moveTo(-21, 16);
  ctx.lineTo(-40, 48);
  ctx.moveTo(21, 16);
  ctx.lineTo(38, 47);
  ctx.stroke();

  ctx.fillStyle = "#f6c7a8";
  ctx.beginPath();
  ctx.arc(0, -19, 23, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#422006";
  ctx.beginPath();
  ctx.arc(0, -31, 21, Math.PI, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(-8, -18, 2.5, 0, Math.PI * 2);
  ctx.arc(8, -18, 2.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#7c2d12";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(0, -10, 8, 0.15 * Math.PI, 0.85 * Math.PI);
  ctx.stroke();
  ctx.restore();
}

function drawTrees(ctx: CanvasRenderingContext2D) {
  ctx.fillStyle = "#475569";
  ctx.fillRect(475, 120, 16, 213);
  ctx.fillStyle = "#166534";
  ctx.beginPath();
  ctx.arc(484, 93, 47, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#15803d";
  ctx.beginPath();
  ctx.arc(447, 118, 35, 0, Math.PI * 2);
  ctx.arc(522, 117, 36, 0, Math.PI * 2);
  ctx.fill();
}

function drawGridOverlay(ctx: CanvasRenderingContext2D) {
  ctx.save();
  ctx.strokeStyle = "rgba(15, 23, 42, 0.08)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= CANVAS_WIDTH; x += 120) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, CANVAS_HEIGHT);
    ctx.stroke();
  }
  for (let y = 0; y <= CANVAS_HEIGHT; y += 90) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(CANVAS_WIDTH, y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawDetections(
  ctx: CanvasRenderingContext2D,
  detections: Detection[],
  variant: "candidate" | "final" | "blurred",
) {
  for (const detection of detections) {
    const color =
      detection.source === "report"
        ? palette.report
        : variant === "candidate" && detection.score < 0.6
          ? palette.falsePositive
          : detection.note?.includes("duplicate")
            ? palette.duplicate
            : palette[detection.label];

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = variant === "candidate" ? 2 : 3;
    ctx.globalAlpha = variant === "candidate" ? 0.82 : 0.96;
    if (detection.note?.includes("duplicate")) {
      ctx.setLineDash([8, 5]);
    }
    ctx.strokeRect(detection.box.x, detection.box.y, detection.box.w, detection.box.h);
    ctx.setLineDash([]);
    drawTag(
      ctx,
      detection.box.x,
      Math.max(8, detection.box.y - 29),
      `${detection.label === "face" ? "face" : "plate"} ${Math.round(detection.score * 100)}%`,
      color,
    );
    ctx.restore();
  }
}

function drawSuppressedHints(
  ctx: CanvasRenderingContext2D,
  candidates: Detection[],
  finalDetections: Detection[],
) {
  const finalIds = new Set(finalDetections.map((detection) => detection.id));
  const suppressed = candidates.filter((candidate) => !finalIds.has(candidate.id));

  ctx.save();
  ctx.strokeStyle = "rgba(245, 158, 11, 0.6)";
  ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 5]);
  for (const detection of suppressed) {
    ctx.fillRect(detection.box.x, detection.box.y, detection.box.w, detection.box.h);
    ctx.strokeRect(detection.box.x, detection.box.y, detection.box.w, detection.box.h);
  }
  ctx.restore();
}

function drawTruth(ctx: CanvasRenderingContext2D, truth: TruthObject[]) {
  ctx.save();
  ctx.strokeStyle = palette.truth;
  ctx.lineWidth = 2;
  ctx.setLineDash([9, 6]);
  ctx.font = "bold 12px Inter, Arial, sans-serif";
  ctx.fillStyle = palette.truth;

  for (const item of truth) {
    ctx.strokeRect(item.box.x, item.box.y, item.box.w, item.box.h);
    ctx.fillText("ground truth", item.box.x, item.box.y + item.box.h + 16);
  }

  ctx.restore();
}

function drawBlurLabels(
  ctx: CanvasRenderingContext2D,
  detections: Detection[],
  padding: number,
) {
  for (const detection of detections) {
    const box = expandBox(detection.box, padding);
    drawTag(ctx, box.x, box.y + box.h + 6, "blurred before display", "#111827");
  }
}

function applyPrivacyFilter(
  target: CanvasRenderingContext2D,
  source: HTMLCanvasElement,
  box: Box,
  options: { method: BlurMethod; radius: number },
) {
  if (box.w <= 0 || box.h <= 0) {
    return;
  }

  if (options.method === "block") {
    target.save();
    target.fillStyle = "rgba(15, 23, 42, 0.86)";
    roundRect(target, box.x, box.y, box.w, box.h, 5);
    target.fill();
    target.fillStyle = "#f8fafc";
    target.font = "bold 14px Inter, Arial, sans-serif";
    target.textAlign = "center";
    target.textBaseline = "middle";
    target.fillText("REDACTED", box.x + box.w / 2, box.y + box.h / 2);
    target.restore();
    return;
  }

  if (options.method === "pixelate") {
    const pixelSize = Math.max(4, Math.round(options.radius * 1.15));
    const small = document.createElement("canvas");
    small.width = Math.max(1, Math.round(box.w / pixelSize));
    small.height = Math.max(1, Math.round(box.h / pixelSize));
    const smallCtx = small.getContext("2d");
    if (!smallCtx) {
      return;
    }
    smallCtx.drawImage(source, box.x, box.y, box.w, box.h, 0, 0, small.width, small.height);
    target.save();
    target.imageSmoothingEnabled = false;
    target.drawImage(small, 0, 0, small.width, small.height, box.x, box.y, box.w, box.h);
    target.restore();
    return;
  }

  target.save();
  target.beginPath();
  target.rect(box.x, box.y, box.w, box.h);
  target.clip();
  target.filter = `blur(${options.radius}px)`;
  const margin = Math.max(12, options.radius * 2);
  const sample = {
    x: Math.max(0, box.x - margin),
    y: Math.max(0, box.y - margin),
    w: Math.min(CANVAS_WIDTH - Math.max(0, box.x - margin), box.w + margin * 2),
    h: Math.min(CANVAS_HEIGHT - Math.max(0, box.y - margin), box.h + margin * 2),
  };
  target.drawImage(source, sample.x, sample.y, sample.w, sample.h, sample.x, sample.y, sample.w, sample.h);
  target.restore();
}

function drawTag(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  color: string,
) {
  ctx.save();
  ctx.font = "bold 13px Inter, Arial, sans-serif";
  const metrics = ctx.measureText(text);
  const width = Math.ceil(metrics.width + 18);
  const height = 23;
  roundRect(ctx, x, y, width, height, 5);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + 9, y + height / 2 + 1);
  ctx.restore();
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
) {
  const safeRadius = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + safeRadius, y);
  ctx.lineTo(x + width - safeRadius, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + safeRadius);
  ctx.lineTo(x + width, y + height - safeRadius);
  ctx.quadraticCurveTo(x + width, y + height, x + width - safeRadius, y + height);
  ctx.lineTo(x + safeRadius, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - safeRadius);
  ctx.lineTo(x, y + safeRadius);
  ctx.quadraticCurveTo(x, y, x + safeRadius, y);
  ctx.closePath();
}
