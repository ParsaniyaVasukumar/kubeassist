/* KubeAssist front end. Pure helpers (rendering, parsing, formatting) are exported for tests; DOM code is at the bottom. */
(function (root) {
  "use strict";

  const STAGES = [["route", "Understand"], ["retrieve", "Search"], ["rewrite", "Rewrite"], ["generate", "Write"]];
  const REDACTION_NAMES = {
    CREDENTIAL_VALUE: "password or token", SECRET_VALUE: "secret value", EMAIL: "email address", PHONE: "phone number",
    AADHAAR: "Aadhaar number", PAN: "PAN", CARD: "card number", AWS_KEY: "AWS key", JWT: "JWT", GITHUB_TOKEN: "GitHub token",
    API_KEY: "API key", GOOGLE_KEY: "Google API key", BEARER_TOKEN: "bearer token", PRIVATE_KEY: "private key",
  };

  // ---------------------------------------------------------------- text helpers
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function renderInline(raw, nSources, turn) {
    // Everything is escaped first, so model output can never inject HTML. Code spans are set aside so that
    // text like `arr[1]` inside backticks is not turned into a citation.
    return esc(raw).split(/(`[^`\n]+`)/).map((part, i) => {
      if (i % 2 === 1) return "<code>" + part.slice(1, -1) + "</code>";
      part = part.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
      part = part.replace(/(^|[\s(])\*([^\s*](?:[^*\n]*[^\s*])?)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");
      part = part.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      part = part.replace(/\[(\d{1,2})\]/g, (m, n) => {
        n = Number(n);
        return n >= 1 && n <= nSources ? `<a class="cite" href="#src-${turn}-${n}" aria-label="Source ${n}">${n}</a>` : m;
      });
      return part;
    }).join("");
  }

  function splitRow(line) {
    let t = line.trim();
    if (t.startsWith("|")) t = t.slice(1);
    if (t.endsWith("|")) t = t.slice(0, -1);
    return t.split("|").map((c) => c.trim());
  }

  const LIST_ITEM = /^\s*([-*\u2022]|\d+[.)])\s+(.*)$/;

  function renderMarkdown(text, nSources, turn) {
    const lines = String(text).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let para = [];
    let i = 0;
    const inline = (t) => renderInline(t, nSources, turn);
    const flush = () => {
      if (para.length) out.push("<p>" + para.map(inline).join("<br>") + "</p>");
      para = [];
    };

    while (i < lines.length) {
      const line = lines[i];

      if (/^\s*```/.test(line)) {                       // fenced code; an unclosed fence (mid-stream) runs to the end
        flush();
        const code = [];
        i++;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
        i++;
        out.push("<pre><code>" + esc(code.join("\n")) + "</code></pre>");
        continue;
      }
      if (/^\s*$/.test(line)) { flush(); i++; continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out.push("<hr>"); i++; continue; }

      const h = line.match(/^#{1,6}\s+(.*)$/);
      if (h) { flush(); out.push("<h4>" + inline(h[1]) + "</h4>"); i++; continue; }

      if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /-/.test(lines[i + 1]) && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1])) {
        flush();
        const head = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(splitRow(lines[i++]));
        out.push('<div class="scroll"><table><thead><tr>' + head.map((c) => "<th>" + inline(c) + "</th>").join("") +
          "</tr></thead><tbody>" + rows.map((r) => "<tr>" + r.map((c) => "<td>" + inline(c) + "</td>").join("") + "</tr>").join("") +
          "</tbody></table></div>");
        continue;
      }

      const li = line.match(LIST_ITEM);
      if (li) {
        flush();
        const ordered = /\d/.test(li[1]);
        const items = [];
        while (i < lines.length) {
          const m = lines[i].match(LIST_ITEM);
          if (!m || /\d/.test(m[1]) !== ordered) break;
          items.push(m[2]);
          i++;
        }
        const tag = ordered ? "ol" : "ul";
        out.push(`<${tag}>` + items.map((t) => "<li>" + inline(t) + "</li>").join("") + `</${tag}>`);
        continue;
      }

      para.push(line.trim());
      i++;
    }
    flush();
    return out.join("\n");
  }

  function docsUrl(source) {
    const path = String(source).replace(/\.md$/, "").replace(/\/?_index$/, "").replace(/^\/+|\/+$/g, "");
    return "https://kubernetes.io/docs/" + (path ? path + "/" : "");
  }

  function fmtSeconds(ms) {
    return ms < 100 ? "under 0.1 s" : (ms / 1000).toFixed(1) + " s";
  }

  function stageSegments(timings) {
    return STAGES.filter(([key]) => (timings || {})[key] > 0).map(([key, label]) => ({ key, label, ms: timings[key] }));
  }

  function describeRedactions(counts) {
    const entries = Object.entries(counts || {}).filter(([, n]) => n > 0);
    if (!entries.length) return "";
    const total = entries.reduce((sum, [, n]) => sum + n, 0);
    const names = [...new Set(entries.map(([k]) => REDACTION_NAMES[k] || k.toLowerCase()))];
    return `Hid ${total} sensitive value${total === 1 ? "" : "s"} (${names.join(", ")}) before sending your question.`;
  }

  function parseBlock(block) {
    let event = "message";
    const data = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event: ")) event = line.slice(7);
      else if (line.startsWith("data: ")) data.push(line.slice(6));
    }
    try { return { event, data: JSON.parse(data.join("\n")) }; } catch (e) { return { event, data: null }; }
  }

  async function* readEvents(body) {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        if (block.trim()) yield parseBlock(block);
      }
    }
  }

  const api = { esc, renderInline, renderMarkdown, docsUrl, fmtSeconds, stageSegments, describeRedactions, parseBlock, readEvents };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.KubeUI = api;

  // ---------------------------------------------------------------- DOM
  if (typeof document === "undefined") return;

  const $ = (sel, el) => (el || document).querySelector(sel);

  function init() {
    const thread = $("#thread"), form = $("#ask"), box = $("#question"), send = $("#send"), empty = $("#empty");
    let history = [], turns = 0, busy = false;

    fetch("/health").then((r) => r.json()).then((h) => { $("#model").textContent = h.model; }).catch(() => {});

    const autosize = () => { box.style.height = "auto"; box.style.height = Math.min(box.scrollHeight, 180) + "px"; };
    box.addEventListener("input", autosize);
    box.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
    });
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = box.value.trim();
      if (!q || busy) return;
      box.value = "";
      autosize();
      ask(q);
    });
    document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
      box.value = b.dataset.example;
      form.requestSubmit();
    }));

    const nearBottom = () => window.innerHeight + window.scrollY >= document.body.scrollHeight - 160;

    function buildTurn(question, n) {
      const art = document.createElement("article");
      art.className = "turn";
      art.innerHTML =
        '<p class="q"></p><div class="grid"><div class="answer streaming" aria-live="polite"></div>' +
        '<aside class="sources" aria-label="Sources"></aside></div>';
      $(".q", art).textContent = question;
      thread.append(art);
      return { art, answer: $(".answer", art), sources: $(".sources", art), n };
    }

    function renderSources(el, sources, n) {
      if (!sources.length) { el.hidden = true; return; }
      el.hidden = false;
      el.innerHTML = '<h3>Sources</h3><ol>' + sources.map((s, i) =>
        `<li id="src-${n}-${i + 1}"><a href="${esc(docsUrl(s.source))}" target="_blank" rel="noopener noreferrer">${esc(s.title || s.source)}</a>` +
        (s.section ? `<span class="where">${esc(s.section)}</span>` : "") +
        `<span class="snip">${esc(s.snippet)}</span></li>`).join("") + "</ol>";
    }

    function renderHow(el, done, trace) {
      const t = done.timings_ms || {};
      const segs = stageSegments(t);
      const total = segs.reduce((sum, s) => sum + s.ms, 0);
      const d = document.createElement("details");
      d.className = "how";
      let html = "<summary>How this answer was made</summary>";
      if (done.cached) {
        html += "<p class=\"note\">Served from the cache, so no search or model calls were made.</p>";
      } else if (segs.length) {
        const label = segs.map((s) => `${s.label} ${fmtSeconds(s.ms)}`).join(", ");
        html += `<div class="bar" role="img" aria-label="Time spent: ${esc(label)}">` +
          segs.map((s) => `<span class="seg s-${s.key}" style="flex-grow:${(s.ms / total).toFixed(4)}"></span>`).join("") + "</div>" +
          '<ul class="legend">' + segs.map((s) => `<li><i class="sw s-${s.key}"></i>${s.label} ${fmtSeconds(s.ms)}</li>`).join("") + "</ul>";
      }
      if (trace && trace.length) html += '<ol class="steps">' + trace.map((l) => `<li>${esc(l)}</li>`).join("") + "</ol>";
      const u = done.usage;
      if (u && u.llm_calls) {
        html += '<dl class="meta"><dt>Model calls</dt><dd>' + u.llm_calls + "</dd><dt>Tokens</dt><dd>" +
          u.prompt_tokens.toLocaleString() + " in, " + u.completion_tokens.toLocaleString() + " out" + (u.estimated ? " (estimated)" : "") +
          "</dd><dt>Cost at list price</dt><dd>$" + u.est_cost_usd.toFixed(4) + " (the free tier is not charged)</dd></dl>";
      }
      const hid = describeRedactions(((done.guardrails || {}).redacted_input) || {});
      if (hid) html += `<p class="note">${esc(hid)}</p>`;
      d.innerHTML = html;
      el.append(d);
    }

    function showError(el, message) {
      el.classList.remove("streaming");
      el.innerHTML = `<p class="error" role="alert">${esc(message)}</p>`;
    }

    async function httpError(res) {
      let detail = "";
      try { const j = await res.json(); if (typeof j.detail === "string") detail = j.detail; } catch (e) { /* not JSON */ }
      const err = new Error(detail);
      if (res.status === 429) err.userMessage = detail || "Too many requests. Wait a moment and try again.";
      else if (res.status === 422) err.userMessage = "That question can't be sent. Keep it under 6,000 characters and try again.";
      else err.userMessage = "The server returned an error. Try again in a moment.";
      return err;
    }

    async function ask(question) {
      busy = true;
      send.disabled = true;
      if (empty) empty.hidden = true;
      const n = ++turns;
      const el = buildTurn(question, n);
      window.scrollTo({ top: document.body.scrollHeight });
      let text = "", sources = [], failed = false, done = null, trace = [];
      const paint = () => {
        const stick = nearBottom();
        el.answer.innerHTML = renderMarkdown(text, sources.length, n);
        if (stick) window.scrollTo({ top: document.body.scrollHeight });
      };
      try {
        const res = await fetch("/ask/stream", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, history: history.slice(-6) }),
        });
        if (!res.ok) throw await httpError(res);
        for await (const { event, data } of readEvents(res.body)) {
          if (event === "status") el.answer.innerHTML = '<p class="status">Searching the documentation\u2026</p>';
          else if (event === "meta") { sources = data.sources || []; renderSources(el.sources, sources, n); }
          else if (event === "token") { text += data; paint(); }
          else if (event === "replace") { text = data; paint(); }
          else if (event === "done") { done = data; trace = data.trace || []; }
          else if (event === "error") { failed = true; showError(el.answer, data.message); }
        }
      } catch (err) {
        failed = true;
        showError(el.answer, err.userMessage || "Can't reach the server. Check your connection and try again.");
      } finally {
        el.answer.classList.remove("streaming");
        if (!failed && text) {
          paint();
          history.push({ role: "user", content: question }, { role: "assistant", content: text });
        }
        if (done) renderHow(el.art, done, trace);
        busy = false;
        send.disabled = false;
        box.focus();
      }
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})(typeof self !== "undefined" ? self : globalThis);
