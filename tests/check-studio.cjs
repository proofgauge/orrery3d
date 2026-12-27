// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { readFile } = require("node:fs/promises");
const { chromium, firefox, webkit } = require("playwright");

async function checkFrameSelection(page, root) {
  await page.setViewportSize({ width: 1280, height: 800 });
  const fps = page.locator("#fps"), play = page.locator("#play");
  const save = page.locator("#exportBtn"), timeline = page.locator("#timeline");
  await fps.fill("");
  assert.ok(await save.isDisabled() && await play.isDisabled());
  await page.locator('.pbtn[data-name="solar-eclipse"]').click();
  await page.locator("#labels").check();
  await page.locator("#resolution").selectOption("640x360");
  await page.locator("#format").selectOption("png");
  await page.locator("#duration").fill("1.5");
  await fps.fill("7");
  assert.equal(await timeline.getAttribute("max"), "9", "10.5 frames must round to ten");
  await fps.fill("");
  await page.locator("#duration").fill("1");
  await fps.fill("5");

  async function waitFrame(index, labels = "0") {
    await page.waitForFunction(([i, expectedLabels]) => {
      const image = document.querySelector("#preview");
      if (!image.complete || !image.naturalWidth || image.style.visibility === "hidden") return false;
      const q = new URL(image.src).searchParams;
      return q.get("preset") === "solar-eclipse" && q.get("labels") === expectedLabels &&
        q.get("duration") === "1" && q.get("fps") === "5" && q.get("frame") === String(i);
    }, [index, labels]);
    assert.equal(await timeline.inputValue(), String(index));
    assert.equal(await page.locator("#frameV").textContent(), "Frame " + index + " / 4");
    assert.equal(await page.locator("#timeV").textContent(), (index / 5).toFixed(3) + " s");
  }
  await waitFrame(0, "1");
  assert.ok(await page.locator("#prev").isDisabled());
  await timeline.press("End");
  await waitFrame(4, "1");
  assert.ok(await page.locator("#next").isDisabled());
  await page.locator("#prev").click();
  await waitFrame(3, "1");
  // A browser can reuse the decoded frame from the End key above without
  // sending another request. Use a fresh URL for the preview we need to hold.
  await page.locator("#labels").uncheck();
  await waitFrame(3);

  // Hold the next preview and the export independently. Use actual server
  // responses to exercise a slow render and a scene change during saving.
  const next = url => url.origin === root.origin && url.pathname === "/api/frame" &&
    url.searchParams.get("frame") === "4" && url.searchParams.get("labels") === "0";
  const saving = url => url.origin === root.origin && url.pathname === "/api/export";
  function gate() {
    let release;
    const ready = new Promise(resolve => { release = resolve; });
    return { release, ready };
  }
  const imageGate = gate(), exportGate = gate();
  await page.route(next, async route => {
    await imageGate.ready;
    await route.continue();
  }, { times: 1 });
  // Capture the server bytes before the browser consumes the response as a
  // Blob. Some browsers return an empty response body after that conversion.
  let serverPng;
  await page.route(saving, async route => {
    await exportGate.ready;
    const response = await route.fetch({ timeout: 60000 });
    assert.equal(response.status(), 200);
    serverPng = await response.body();
    assert.equal(serverPng.length, Number(response.headers()["content-length"]));
    await route.fulfill({ response, body: serverPng });
  }, { times: 1 });
  const nextRequest = page.waitForRequest(req => next(new URL(req.url())));
  await play.click();
  await nextRequest;
  await waitFrame(3);
  const request = page.waitForRequest(req => saving(new URL(req.url())));
  await save.click();
  const body = (await request).postDataJSON();
  assert.equal(body.preset, "solar-eclipse");
  assert.equal(body.labels, false);
  assert.equal(body.snapshot_frame, 3);
  assert.equal(body.fps, 5);
  await play.click();
  const delayed = page.waitForResponse(res => next(new URL(res.url())));
  imageGate.release();
  await (await delayed).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  await waitFrame(3);
  assert.match(await play.textContent(), /Play/);

  await fps.fill("");
  await page.locator('.pbtn[data-name="inner-solar"]').click();
  const download = page.waitForEvent("download");
  const encoded = page.waitForResponse(res => saving(new URL(res.url())));
  exportGate.release();
  const file = await download;
  assert.equal(file.suggestedFilename(), "orrery3d-solar-eclipse-frame-3.png");
  const png = await readFile(await file.path());
  assert.equal((await encoded).status(), 200);
  assert.ok(png.equals(serverPng));
  assert.equal(png.toString("hex", 0, 8), "89504e470d0a1a0a");
  assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [640, 360]);
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => [...document.images].some(i => i.complete && i.naturalWidth > 0));
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({ width, height: 760 });
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const view = await page.evaluate(() => {
        const fields = [...document.querySelectorAll("input:not([type=hidden]),textarea,select")];
        const missing = fields.filter(el => {
          const named = [...el.labels].some(label =>
            label.control === el && label.textContent.trim() !== "");
          return !named && !el.getAttribute("aria-label")?.trim();
        });
        const controls = [...fields, ...document.querySelectorAll("button, a[href]")];
        const outside = controls.filter(el => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && (r.left < -2 || r.right > innerWidth + 2);
        });
        return {
          pageWidth: document.documentElement.scrollWidth,
          preview: Math.max(...[...document.images].map(i => i.clientWidth)),
          count: fields.length,
          unlabeled: missing.map(el => el.id),
          outside: outside.map(el => el.id || el.textContent.trim()),
        };
      });
      assert.ok(view.count > 0);
      assert.deepEqual(view.unlabeled, [], "Fields need an accessible name");
      assert.deepEqual(view.outside, [], "Controls must fit at " + width + " px");
      assert.equal(view.pageWidth, width);
      assert.ok(view.preview >= Math.min(200, width * 0.6), JSON.stringify(view));
    }
    const label = page.locator('label[for="tilt"]');
    await label.click();
    assert.ok(await page.locator('#tilt').evaluate(el => document.activeElement === el));
    await checkFrameSelection(page, root);
    assert.deepEqual(errors, []);
    console.log("Studio passed at eight widths and preserved the visible PNG frame");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
