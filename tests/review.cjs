// Run from the repository root with playwright-core on NODE_PATH and Chrome installed.
// Pass --snapshot to update the inline review image from this synthetic fixture.
const { chromium } = require("playwright-core");
const { readFileSync } = require("node:fs");
const assert = require("node:assert/strict");

async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 780, height: 990 }, deviceScaleFactor: 1 });
  const errors = [];
  page.setDefaultTimeout(4000);
  await page.route("**/*", (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><body></body>" }),
  );
  await page.goto("https://host.example/");
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  const html = readFileSync("src/jolt/review.html", "utf8");
  const wav = Buffer.alloc(44 + 3200);
  wav.write("RIFF");
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(16000, 24);
  wav.writeUInt32LE(32000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(wav.length - 44, 40);
  await page.evaluate(
    ({ html, bytes }) => {
      const candidates = [
        ["Warmup.mp4", 11.2, "Abrupt rise after a quieter stretch"],
        ["Take 04.mov", 44.8, "Caption match · “one more try”"],
        ["Replay.mp4", 81.4, "Visual change across the frame"],
        ["Final take.mov", 22.1, "12.6 dB above nearby audio"],
        ["Outtakes.mp4", 105.5, "Cluster of bursts"],
        ["Take 02.mov", 123, "Visual change across the frame"],
        ["<b>Literal</b>.mp4", 50, "<img src=x>"],
      ].map(([file, start, reason], i) => ({
        file,
        start,
        end: start + [1.9, 2.5, 1.7, 2.3, 1.5, 2, 1][i],
        reason,
        time: start + 1,
      }));
      const request = {
        style: "playful",
        output: "studio-highlights.mp4",
        target_seconds: 25,
        ranges: candidates.slice(0, 4).map(({ file, start, end }) => ({ file, start, end })),
      };
      function plan(request) {
        let duration = 0;
        const clips = [],
          anchors = [],
          cues = [];
        request.ranges.forEach(({ file, start, end }, i) => {
          const len = [5.8, 7.2, 4.8, 6.2][i];
          const at = duration + len * 0.38;
          clips.push({ file, start: start - len * 0.38, duration: len });
          anchors.push({ range_index: i, start: at, end: at + end - start, file });
          if (request.style !== "clean")
            cues.push({
              at: at + end - start + 0.1,
              duration: [1.1, 1.4, 0.7, 1.2][i],
              sound: ["coin", "chimes", "ping", "pop"][i],
            });
          duration += len;
        });
        return { request, duration, anchors, edit: { clips, cues, output: request.output } };
      }
      const frame = document.createElement("iframe");
      frame.sandbox = "allow-scripts";
      frame.style = "width:100%;height:950px;border:0";
      document.body.style.margin = "0";
      window.calls = [];
      addEventListener("message", ({ data: m }) => {
        const reply = (payload) => frame.contentWindow.postMessage({ jsonrpc: "2.0", ...payload }, "*");
        if (m.method === "ui/initialize")
          reply({
            id: m.id,
            result: { protocolVersion: "2026-01-26", hostCapabilities: { serverTools: {} } },
          });
        if (m.method === "ui/notifications/initialized")
          reply({
            method: "ui/notifications/tool-result",
            params: {
              structuredContent: {
                ...plan(request),
                candidates: candidates.slice(0, 4),
                alternatives: candidates.slice(4),
                note: "Review each pick before exporting. Audio peaks, visual changes and caption matches are suggestions.",
              },
            },
          });
        if (m.method === "tools/call") {
          const { name, arguments: args } = m.params;
          window.calls.push(name);
          if (name === "preview_frames") {
            const jpeg = document.createElement("canvas").toDataURL("image/jpeg").split(",")[1];
            reply({id: m.id, result:{content:[{type:"image",mimeType:"image/jpeg",data:jpeg}]}});
            return;
          }
          const payload =
            name === "plan_punchlines"
              ? plan(args.request)
              : name === "repair_mix"
                ? { edit: args.edit, added_dips: 1, inactive_indices: [], unresolved_indices: [] }
                : name === "audition_cue"
                  ? { data: bytes }
                  : { output: args.edit.output };
          reply({ id: m.id, result: { structuredContent: payload } });
        }
      });
      frame.srcdoc = html;
      document.body.append(frame);
    },
    { html, bytes: wav.toString("base64") },
  );
  const app = page.frameLocator("iframe");
  const click = (name) => app.getByRole("button", { name, exact: true }).click({ timeout: 3500 });
  await app.locator("#intro").waitFor({ timeout: 3500 });
  if (process.argv.includes("--snapshot"))
    await page.screenshot({ path: "review.png", clip: await app.locator("main").boundingBox() });
  await app.locator("#deck summary").click();
  await click("Preview coin");
  await page.waitForFunction(() => window.calls.includes("audition_cue"));
  await click("Swap pick 2");
  assert.equal(await app.locator("#alternates img").count(), 0);
  await click("Use Outtakes.mp4 at 01:46.5");
  await app.getByText("Outtakes.mp4", { exact: true }).waitFor({ timeout: 2500 });
  await click("Remove pick 3");
  await page.waitForFunction(() => window.calls.filter((x) => x === "plan_punchlines").length === 2);
  await app.locator("#aspect").selectOption("9:16");
  await page.waitForFunction(() => window.calls.filter((x) => x === "plan_punchlines").length === 3);
  assert.equal(await app.locator("#aspect").inputValue(), "9:16");
  await click("Style clean");
  await app.locator("#previews button").first().waitFor({ state: "hidden", timeout: 2000 });
  await click("Style troll");
  await click("Adjust pick 1");
  assert.equal(await page.evaluate(() => window.calls.includes("preview_frames")), false);
  await click("Share 3 frames with this client");
  await app.locator("#alternates img").waitFor();
  await app.getByLabel("Beat", { exact: true }).selectOption("deadpan");
  await app.getByLabel("Zoom", { exact: true }).selectOption("1.5");
  await click("Apply");
  await app.getByText("deadpan · 1.5×", { exact: true }).waitFor({ timeout: 3000 });
  await click("Adjust pick 1");
  assert.equal(await app.locator("#alternates img").count(), 0);
  await click("Move later");
  await app.locator(".tune").first().filter({hasText:"Outtakes.mp4"}).waitFor({ timeout: 3000 });
  await click("Adjust pick 1");
  await click("Add replay");
  await app.getByText("Replay · callback · 1.25×").waitFor({ timeout: 3000 });
  await click("Undo");
  assert.equal(await app.locator("#list .row").count(), 3);
  await click("Repair mix");
  await click("Export MP4");
  await click("Cancel");
  assert.equal(await page.evaluate(() => window.calls.includes("render_edit")), false);
  await page.setViewportSize({ width: 350, height: 1050 });
  assert(await app.locator("main").evaluate((el) => el.scrollWidth <= el.clientWidth));
  await click("Export MP4");
  await click("Confirm export");
  await app.getByText("EXPORTED").waitFor({ timeout: 2500 });
  assert.equal(await page.evaluate(() => window.calls.filter((c) => c === "render_edit").length), 1);
  assert.deepEqual(errors, []);
  console.log("Inline review passed");
}
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    await run(browser);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
