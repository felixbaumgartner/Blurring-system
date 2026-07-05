import { createServer } from "node:http";
import { appendFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { extname, join, resolve } from "node:path";

const port = Number(process.argv[2] ?? 5174);
const root = resolve("dist");
const logFile = resolve("output/serve-dist.log");

const contentTypes = new Map([
  [".html", "text/html; charset=utf-8"],
  [".js", "text/javascript; charset=utf-8"],
  [".css", "text/css; charset=utf-8"],
  [".svg", "image/svg+xml"],
  [".png", "image/png"],
  [".jpg", "image/jpeg"],
]);

const server = createServer(async (request, response) => {
  const url = new URL(request.url ?? "/", `http://${request.headers.host ?? "127.0.0.1"}`);
  const pathname = decodeURIComponent(url.pathname);
  const filePath = resolve(pathname === "/" ? join(root, "index.html") : join(root, pathname));

  if (!filePath.startsWith(root)) {
    response.writeHead(403);
    response.end("Forbidden");
    return;
  }

  try {
    const file = await readFile(filePath);
    response.writeHead(200, {
      "content-type": contentTypes.get(extname(filePath)) ?? "application/octet-stream",
    });
    response.end(file);
  } catch {
    response.writeHead(404);
    response.end("Not found");
  }
});

function log(message) {
  appendFileSync(logFile, `${new Date().toISOString()} ${message}\n`);
}

process.on("uncaughtException", (error) => {
  log(`uncaughtException: ${error.stack ?? error.message}`);
  process.exit(1);
});

process.on("unhandledRejection", (error) => {
  log(`unhandledRejection: ${error instanceof Error ? error.stack : String(error)}`);
  process.exit(1);
});

server.on("error", (error) => {
  log(`server error: ${error.stack ?? error.message}`);
});

server.listen(port, "127.0.0.1", () => {
  log(`listening http://127.0.0.1:${port}/ root=${root}`);
  try {
    console.log(`Blurring System preview: http://127.0.0.1:${port}/`);
  } catch {
    // Hidden Windows process launches may not provide a writable console.
  }
});
