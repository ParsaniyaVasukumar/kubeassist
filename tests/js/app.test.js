const test = require("node:test");
const assert = require("node:assert/strict");
const K = require("../../src/api/static/app.js");

const md = (t, n = 3) => K.renderMarkdown(t, n, 1);

test("model output can never inject HTML", () => {
  for (const payload of ['<script>alert(1)</script>', '<img src=x onerror=alert(1)>', '"><svg onload=alert(1)>']) {
    const html = md(payload);
    assert.ok(!/<(script|img|svg)/i.test(html), html);
  }
  assert.ok(md("<b>x</b>").includes("&lt;b&gt;"));
});

test("code blocks and inline code are escaped and left alone", () => {
  const html = md("```yaml\nkey: <value>\nref: [1]\n```");
  assert.ok(html.includes("<pre><code>key: &lt;value&gt;\nref: [1]</code></pre>"));
  assert.ok(!html.includes("cite"));
  assert.ok(md("use `arr[1]` here").includes("<code>arr[1]</code>"));
});

test("an unclosed fence (mid-stream) renders as code instead of breaking", () => {
  const html = md("Run:\n```bash\nkubectl get pods");
  assert.ok(html.includes("<p>Run:</p>") && html.includes("<pre><code>kubectl get pods</code></pre>"));
});

test("citations link only to sources that exist", () => {
  const html = md("Pods are units [1][3] and more [7].", 3);
  assert.ok(html.includes('href="#src-1-1"') && html.includes('href="#src-1-3"'));
  assert.ok(html.includes("[7]") && !html.includes("src-1-7"));
});

test("links must be http(s); javascript: links stay as plain text", () => {
  assert.ok(md("[docs](https://kubernetes.io/docs/)").includes('href="https://kubernetes.io/docs/" target="_blank" rel="noopener noreferrer"'));
  const bad = md("[x](javascript:alert(1))");
  assert.ok(!bad.includes("<a "), bad);
  assert.ok(!md('[x](https://a.com/" onmouseover="alert(1))').includes(' onmouseover="'));
});

test("bold, headings, lists and rules", () => {
  assert.ok(md("**NoSchedule** blocks").includes("<strong>NoSchedule</strong>"));
  assert.ok(md("## Title").includes("<h4>Title</h4>"));
  assert.ok(md("- a\n- b").includes("<ul><li>a</li><li>b</li></ul>"));
  assert.ok(md("1. a\n2. b").includes("<ol><li>a</li><li>b</li></ol>"));
  assert.ok(md("text\n\n---\n\nmore").includes("<hr>"));
  assert.ok(!md("**bold** line").includes("<ul>"));
});

test("tables render with escaped cells", () => {
  const html = md("| Effect | Meaning |\n|---|---|\n| `NoSchedule` | <b>blocks</b> |");
  assert.ok(html.includes("<th>Effect</th>") && html.includes("<code>NoSchedule</code>") && html.includes("&lt;b&gt;"));
});

test("single newlines inside a paragraph become line breaks", () => {
  assert.ok(md("NoSchedule: blocks\nNoExecute: evicts").includes("blocks<br>NoExecute"));
});

test("docsUrl maps repo paths to kubernetes.io pages", () => {
  assert.equal(K.docsUrl("concepts/workloads/pods/pod-lifecycle.md"), "https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/");
  assert.equal(K.docsUrl("concepts/workloads/pods/_index.md"), "https://kubernetes.io/docs/concepts/workloads/pods/");
  assert.equal(K.docsUrl("_index.md"), "https://kubernetes.io/docs/");
});

test("timing helpers", () => {
  assert.equal(K.fmtSeconds(6548.4), "6.5 s");
  assert.equal(K.fmtSeconds(40), "under 0.1 s");
  const segs = K.stageSegments({ route: 1000, retrieve: 6500, generate: 1100, total: 9000, rewrite: 0 });
  assert.deepEqual(segs.map((s) => s.label), ["Understand", "Search", "Write"]);
  assert.deepEqual(K.stageSegments(undefined), []);
});

test("redaction notice", () => {
  assert.equal(K.describeRedactions({}), "");
  assert.equal(K.describeRedactions({ CREDENTIAL_VALUE: 1 }), "Hid 1 sensitive value (password or token) before sending your question.");
  assert.ok(K.describeRedactions({ EMAIL: 2, PAN: 1 }).startsWith("Hid 3 sensitive values (email address, PAN)"));
});

test("SSE parsing, including events split across network chunks", async () => {
  assert.deepEqual(K.parseBlock('event: token\ndata: "hel"'), { event: "token", data: "hel" });
  assert.equal(K.parseBlock("event: done\ndata: {broken").data, null);
  const enc = new TextEncoder();
  const chunks = ['event: meta\ndata: {"a":1}\n\nevent: tok', 'en\ndata: "hi"\n\nevent: done\ndata: {}\n\n'];
  const body = { getReader() { let i = 0; return { read: async () => (i < chunks.length ? { value: enc.encode(chunks[i++]), done: false } : { done: true }) }; } };
  const seen = [];
  for await (const e of K.readEvents(body)) seen.push(e);
  assert.deepEqual(seen.map((e) => e.event), ["meta", "token", "done"]);
  assert.equal(seen[1].data, "hi");
});

test("single-asterisk italics work, but arithmetic and bullets are left alone", () => {
  assert.ok(md("To *attract* Pods").includes("<em>attract</em>"));
  assert.ok(md("**bold** and *soft*").includes("<strong>bold</strong> and <em>soft</em>"));
  assert.ok(!md("2 * 3 * 4").includes("<em>"));
  assert.ok(!md("use `*` as a wildcard, then `*` again").includes("<em>"));
  assert.ok(md("* item one\n* item two").includes("<ul><li>item one</li><li>item two</li></ul>"));
});
