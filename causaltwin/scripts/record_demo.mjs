// Record the CausalTwin demo: Playwright drives the UI while Kokoro narration
// plays over it. The video is recorded by Playwright itself (recordVideo), the
// narration wavs are muxed afterwards by scripts/mux_demo.sh.
//
//   node causaltwin/scripts/record_demo.mjs [--only step_id,step_id]
//
// Reads:
//   causaltwin/docs/audio/manifest.json   steps, actions and audio durations
// Writes:
//   out/demo/video/*.webm                  the raw recording
//   out/demo/recording.json                offsets the muxer needs
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..", "..");
const PLAYWRIGHT = "/home/dhanushsr/.npm/_npx/86170c4cd1c5da32/node_modules/playwright/index.mjs";

const { chromium } = await import(PLAYWRIGHT);

const manifest = JSON.parse(
  fs.readFileSync(path.join(ROOT, "causaltwin/docs/audio/manifest.json"), "utf8"),
);
const config = JSON.parse(
  fs.readFileSync(path.join(ROOT, "causaltwin/docs/demo_steps.json"), "utf8"),
);

const args = process.argv.slice(2);
const onlyArg = args.includes("--only") ? args[args.indexOf("--only") + 1] : null;
const only = onlyArg ? new Set(onlyArg.split(",").map((s) => s.trim())) : null;
const steps = only ? manifest.steps.filter((s) => only.has(s.id)) : manifest.steps;

const OUT = path.join(ROOT, "out", "demo");
const VIDEO_DIR = path.join(OUT, "video");
fs.mkdirSync(VIDEO_DIR, { recursive: true });
for (const f of fs.readdirSync(VIDEO_DIR)) {
  if (f.endsWith(".webm")) fs.unlinkSync(path.join(VIDEO_DIR, f));
}

// Playwright's recorded video has no mouse pointer, so we draw one in the page
// and move it with the real mouse position.
const CURSOR_JS = `
(() => {
  if (window.__ctCursor) return;
  const el = document.createElement("div");
  el.id = "__ct_cursor";
  el.style.cssText = "position:fixed;left:0;top:0;width:26px;height:26px;z-index:2147483647;" +
    "pointer-events:none;will-change:transform;transition:none;";
  el.innerHTML = '<svg width="26" height="26" viewBox="0 0 26 26" xmlns="http://www.w3.org/2000/svg">' +
    '<path d="M2 1 L2 20 L7.5 14.8 L10.8 23 L14.6 21.4 L11.4 13.4 L19 12.8 Z" ' +
    'fill="#ffffff" stroke="#1a1a1a" stroke-width="1.6" stroke-linejoin="round"/></svg>';
  document.documentElement.appendChild(el);
  const ripple = document.createElement("div");
  ripple.id = "__ct_ripple";
  ripple.style.cssText = "position:fixed;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;" +
    "border:3px solid #ff4b4b;opacity:0;z-index:2147483647;pointer-events:none;transition:none;";
  document.documentElement.appendChild(ripple);
  const style = document.createElement("style");
  style.textContent = "*, *::before, *::after { cursor: none !important; }";
  document.head.appendChild(style);
  const move = (e) => {
    el.style.transform = "translate(" + (e.clientX - 2) + "px," + (e.clientY - 2) + "px)";
  };
  document.addEventListener("mousemove", move, true);
  document.addEventListener("mousedown", (e) => {
    ripple.style.transition = "none";
    ripple.style.opacity = "0.9";
    ripple.style.transform = "translate(" + e.clientX + "px," + e.clientY + "px)";
    setTimeout(() => {
      ripple.style.transition = "opacity .35s ease-out";
      ripple.style.opacity = "0";
    }, 60);
  }, true);
  window.__ctCursor = true;
})();
`;

async function ensureCursor(page) {
  await page.evaluate(CURSOR_JS).catch(() => {});
}

async function smoothMove(page, x, y) {
  await page.mouse.move(x, y, { steps: 30 });
}

async function clickAt(page, locator, label) {
  await locator.scrollIntoViewIfNeeded();
  const box = await locator.boundingBox();
  if (!box) throw new Error(`no box for ${label}`);
  await smoothMove(page, box.x + box.width / 2, box.y + box.height / 2);
  await page.waitForTimeout(120);
  await locator.click();
}

async function setSlider(page, label, target) {
  // Streamlit renders an <input type="range"> with the widget label as its
  // aria-label. There is no [role=slider] element.
  const input = page.locator(`input[type="range"][aria-label="${label}"]`).first();
  if (!(await input.count())) throw new Error(`slider not found: ${label}`);

  await input.scrollIntoViewIfNeeded();
  const box = await input.boundingBox();
  const min = Number(await input.getAttribute("min"));
  const max = Number(await input.getAttribute("max"));
  const before = Number(await input.inputValue());

  // Move the real mouse to the visible thumb, then drive the value from the
  // keyboard so the number is exact.
  const thumb = page.locator('[data-testid="stSliderThumbValue"]').first();
  const thumbBox = await thumb.boundingBox().catch(() => null);
  if (thumbBox) {
    await smoothMove(page, thumbBox.x + thumbBox.width / 2, thumbBox.y + thumbBox.height / 2);
  } else if (box) {
    await smoothMove(page, box.x, box.y);
  }
  await input.evaluate((el) => el.focus());
  await page.waitForTimeout(150);

  let current = Number(await input.inputValue());
  const key = target > current ? "ArrowRight" : "ArrowLeft";
  let guard = 0;
  while (current !== target && guard < 200) {
    await page.keyboard.press(key);
    await page.waitForTimeout(30);
    const next = Number(await input.inputValue());
    if (!Number.isFinite(next) || next === current) break;
    current = next;
    guard += 1;
  }
  const after = Number(await input.inputValue());
  if (after !== target) {
    throw new Error(`slider ${label}: wanted ${target}, got ${after}`);
  }
  return { type: "slider", label, target, before, after, min, max };
}

async function selectOption(page, label, value) {
  let combo = page.locator(`input[role="combobox"][aria-label="${label}"]`).first();
  if (!(await combo.count())) {
    combo = page.getByText(label, { exact: true }).locator("..")
      .locator("..")
      .locator('[role="combobox"] input').first();
  }
  if (!(await combo.count())) throw new Error(`combobox not found: ${label}`);
  await combo.scrollIntoViewIfNeeded();
  const box = await combo.boundingBox();
  if (box) await smoothMove(page, box.x + box.width / 2, box.y + box.height / 2);
  await combo.click();
  await page.waitForTimeout(400);

  await combo.fill(value);
  await page.waitForTimeout(250);
  const option = page.getByRole("option", { name: value, exact: true }).first();
  if (await option.count()) await option.click();
  else await page.keyboard.press("Enter");
  await page.waitForTimeout(400);
  const selected = await combo.inputValue().catch(() => "");
  if (selected && selected !== value) {
    throw new Error(`select ${label}: wanted ${value}, still shows ${selected}`);
  }
  return { type: "select", label, value };
}

async function setCheckbox(page, label, wanted) {
  const box = page.locator(`input[type="checkbox"][aria-label="${label}"]`).first();
  if (!(await box.count())) {
    const alt = page.getByRole("checkbox").filter({ hasText: label }).first();
    if (!(await alt.count())) throw new Error(`checkbox not found: ${label}`);
    return alt;
  }
  const checked = await box.isChecked();
  if (checked !== wanted) {
    const b = await box.boundingBox();
    if (b) await smoothMove(page, b.x + b.width / 2, b.y + b.height / 2);
    await box.click({ force: true });
  }
  await page.waitForTimeout(600);
  return box;
}

async function scrollToText(page, text) {
  const ok = await page.evaluate((needle) => {
    const nodes = Array.from(document.querySelectorAll("body *"));
    const hit = nodes.find((n) => {
      if (n.children.length > 3) return false;
      const t = (n.textContent || "").trim();
      if (!t.includes(needle)) return false;
      // only elements that are actually on screen (Streamlit keeps inactive
      // tab panels in the DOM but hidden)
      const r = n.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && n.offsetParent !== null;
    });
    if (!hit) return false;
    hit.scrollIntoView({ block: "center", behavior: "instant" });
    return true;
  }, text);
  if (!ok) console.warn(`  ! scroll target not found: ${text}`);
  await page.waitForTimeout(400);
}

const browser = await chromium.launch({
  headless: true,
  args: ["--force-device-scale-factor=1", "--autoplay-policy=no-user-gesture-required"],
});
const context = await browser.newContext({
  viewport: { width: 1920, height: 1080 },
  deviceScaleFactor: 1,
  recordVideo: { dir: VIDEO_DIR, size: { width: 1920, height: 1080 } },
});
const page = await context.newPage();
const videoStart = Date.now();

page.on("pageerror", (err) => console.error("PAGE ERROR:", err.message));
page.on("console", (msg) => {
  if (msg.type() === "error") console.error("CONSOLE ERROR:", msg.text());
});

await page.goto(config.app_url, { waitUntil: "domcontentloaded" });
await page.waitForSelector("text=CausalTwin", { timeout: 60000 });
await page.waitForTimeout(2500);
await ensureCursor(page);

const t0 = Date.now();
const offset = (t0 - videoStart) / 1000;
console.log(`page ready in ${offset.toFixed(2)}s; video starts ${offset.toFixed(2)}s earlier`);

const report = [];
let onSlides = false;
let previousStepEnd = t0;
for (const step of steps) {
  // Keep the UI and the concatenated voiceover in lockstep. A slow Streamlit
  // rerun must extend the video beat instead of causing subsequent actions to
  // pile up and race through the hardware view.
  const due = Math.max(t0 + step.start * 1000, previousStepEnd);
  if (due > Date.now()) await page.waitForTimeout(due - Date.now());

  const log = { id: step.id, view: step.view, actions: [] };
  if (step.view === "slide") {
    const url = `${config.slides_url}#${step.slide}`;
    if (onSlides) {
      await page.evaluate((h) => { window.location.hash = h; }, step.slide);
    } else {
      await page.goto(url, { waitUntil: "domcontentloaded" });
      onSlides = true;
    }
    await page.waitForTimeout(500);
    await ensureCursor(page);
  } else {
    if (onSlides) {
      await page.goto(config.app_url, { waitUntil: "domcontentloaded" });
      await page.waitForSelector("text=CausalTwin", { timeout: 60000 });
      await page.waitForTimeout(2200);
      await ensureCursor(page);
      onSlides = false;
    }
    for (const action of step.actions || []) {
      if (action.type === "tab") {
        await clickAt(page, page.getByRole("tab", { name: action.name }), action.name);
        await page.waitForTimeout(900);
      } else if (action.type === "slider") {
        const r = await setSlider(page, action.label, action.value);
        log.actions.push(r);
        await page.waitForTimeout(700);
      } else if (action.type === "select") {
        const r = await selectOption(page, action.label, action.value);
        log.actions.push(r);
      } else if (action.type === "checkbox") {
        await setCheckbox(page, action.label, action.value);
        log.actions.push({ type: "checkbox", ...action });
      } else if (action.type === "scroll_to") {
        await scrollToText(page, action.text);
        if (action.wait_for) {
          await page.waitForFunction((needle) => {
            return Array.from(document.querySelectorAll("body *")).some((node) => {
              if (node.children.length > 3 || !(node.textContent || "").includes(needle)) return false;
              const rect = node.getBoundingClientRect();
              return rect.width > 0 && rect.height > 0 && node.offsetParent !== null;
            });
          }, action.wait_for, { timeout: 10000 });
        }
      } else if (action.type === "scroll") {
        await page.mouse.move(1200, 600);
        await page.mouse.wheel(0, action.y);
        await page.waitForTimeout(400);
      } else if (action.type === "pause") {
        await page.waitForTimeout(action.ms);
      }
      await ensureCursor(page);
    }
  }
  console.log(`  step ${step.id} (${step.duration}s)`);
  report.push(log);
  previousStepEnd = Math.max(Date.now(), due + step.duration * 1000);
}

// Hold the last frame for a beat.
await page.waitForTimeout(1200);
const video = page.video();
await page.close();
// Playwright flushes the .webm only when the context closes.
await context.close();
await browser.close();

const rawVideo = path.join(OUT, "video.webm");
let files = [];
for (let i = 0; i < 40; i += 1) {
  files = fs.readdirSync(VIDEO_DIR).filter((f) => f.endsWith(".webm"));
  if (files.length) break;
  await new Promise((r) => setTimeout(r, 250));
}
if (!files.length) {
  throw new Error(`no video file produced in ${VIDEO_DIR}: ${fs.readdirSync(VIDEO_DIR)}`);
}
fs.copyFileSync(path.join(VIDEO_DIR, files[0]), rawVideo);
fs.writeFileSync(
  path.join(OUT, "recording.json"),
  JSON.stringify({ offset, video: rawVideo, steps: report }, null, 2),
);
console.log(`raw video: ${rawVideo} (${files[0]})`);
console.log(`offset: ${offset.toFixed(3)}s`);
