// The agent page: ask a question, then draw each step as the server streams it.
// Everything from the model or the database is inserted as text, never as HTML.

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const OUTPUT_LINES = 12;
  let database = null;
  let running = false;

  function el(tag, props, children) {
    const node = document.createElement(tag);
    Object.assign(node, props || {});
    (children || []).forEach((c) => node.append(c));
    return node;
  }

  // ---- the database card and the examples ----------------------------------------
  async function loadDatabases() {
    try {
      const res = await fetch("/agent/databases");
      const list = await res.json();
      database = list[0];
    } catch (e) {
      $("db-title").textContent = "Could not load the database list";
      return;
    }
    if (!database) {
      $("db-title").textContent = "No database is bundled";
      return;
    }
    $("db-title").textContent = database.title;
    $("db-description").textContent = database.description;
    $("tables").replaceChildren(
      ...database.tables.map((t) =>
        el("li", {}, [el("b", { textContent: t.name }), el("span", { textContent: t.columns.join(", ") })])
      )
    );
    $("examples").replaceChildren(
      ...database.examples.map((q) =>
        el("button", { type: "button", textContent: q, onclick: () => ask(q) })
      )
    );
  }

  $("tables-toggle").addEventListener("click", () => {
    const tables = $("tables");
    tables.hidden = !tables.hidden;
    $("tables-toggle").setAttribute("aria-expanded", String(!tables.hidden));
    $("tables-toggle").textContent = tables.hidden ? "Show tables" : "Hide tables";
  });

  // ---- one step ------------------------------------------------------------------
  function describeArgs(args) {
    if (!args) return "";
    if (args.sql !== undefined) return "";
    return Object.entries(args)
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
  }

  function outputBlock(text) {
    const lines = text.split("\n");
    const pre = el("pre", { className: "code output", textContent: lines.slice(0, OUTPUT_LINES).join("\n") });
    if (lines.length <= OUTPUT_LINES) return [pre];
    const more = el("button", {
      type: "button",
      className: "btn-link",
      textContent: `Show all ${lines.length} lines`,
      onclick: () => {
        pre.textContent = text;
        more.remove();
      },
    });
    return [pre, more];
  }

  function drawStep(step) {
    const failed = !step.ok;
    const label = step.tool === "reminder" ? "reminded to use the tools" : step.tool;
    const state = failed ? "error" : "ok";
    const top = el("div", { className: "step-top" }, [
      el("span", { className: "step-num", textContent: `${step.index}.` }),
      el("span", { className: "tool", textContent: label }),
      el("span", { className: "step-args", textContent: describeArgs(step.arguments) }),
      el("span", {
        className: "step-state" + (failed ? " failed" : ""),
        textContent: `${state} · ${step.seconds.toFixed(1)} s`,
      }),
    ]);
    const parts = [top];
    if (step.arguments && step.arguments.sql !== undefined) {
      parts.push(el("pre", { className: "code", textContent: step.arguments.sql }));
    }
    if (step.tool !== "reminder" && step.output) parts.push(...outputBlock(step.output));
    $("steps").append(el("li", { className: "step" + (failed ? " failed" : "") }, parts));
  }

  // ---- the answer ----------------------------------------------------------------
  function isNumber(v) {
    return typeof v === "number";
  }

  function drawTable(result) {
    if (result.error) return el("p", { className: "message", textContent: `The query failed: ${result.error}` });
    if (!result.rows.length) return el("p", { className: "message", textContent: "The query returned no rows." });
    const numeric = result.columns.map((_, i) => result.rows.every((r) => r[i] === null || isNumber(r[i])));
    const head = el("tr", {}, result.columns.map((c, i) => el("th", { textContent: c, className: numeric[i] ? "num" : "" })));
    const body = result.rows.map((r) =>
      el("tr", {}, r.map((v, i) => el("td", { textContent: v === null ? "NULL" : String(v), className: numeric[i] ? "num" : "" })))
    );
    const table = el("table", {}, [el("thead", {}, [head]), el("tbody", {}, body)]);
    const note = result.truncated ? [el("p", { className: "muted", textContent: `First ${result.rows.length} rows.` })] : [];
    return el("div", {}, [table, ...note]);
  }

  function drawAnswer(a) {
    $("answer-card").hidden = false;
    const calls = `${a.model_calls} model call${a.model_calls === 1 ? "" : "s"}`;
    $("answer-stats").textContent = `${calls} · ${a.tokens.toLocaleString()} tokens · ${a.seconds.toFixed(1)} s`;
    $("answer-message").hidden = a.ok;
    $("answer-message").textContent = a.ok ? "" : a.message;
    $("answer-sql-box").hidden = !a.sql;
    $("answer-sql").textContent = a.sql || "";
    $("answer-result").replaceChildren(a.ok && a.result ? drawTable(a.result) : "");
  }

  $("copy-sql").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("answer-sql").textContent);
      $("copy-sql").textContent = "Copied";
      setTimeout(() => ($("copy-sql").textContent = "Copy"), 1500);
    } catch (e) {
      /* clipboard unavailable: the SQL can still be selected */
    }
  });

  // ---- asking --------------------------------------------------------------------
  function setRunning(on, text) {
    running = on;
    $("ask-button").disabled = on;
    $("status").textContent = text || "";
  }

  function parseEvent(block) {
    let event = "message";
    const data = [];
    block.split("\n").forEach((line) => {
      if (line.startsWith("event: ")) event = line.slice(7);
      else if (line.startsWith("data: ")) data.push(line.slice(6));
    });
    return data.length ? { event, data: JSON.parse(data.join("\n")) } : null;
  }

  async function ask(question) {
    question = (question || "").trim();
    if (!question || running || !database) return;
    $("question").value = question;
    $("steps").replaceChildren();
    $("steps-card").hidden = false;
    $("answer-card").hidden = true;
    const started = Date.now();
    let steps = 0;
    const tick = setInterval(() => {
      const s = Math.round((Date.now() - started) / 1000);
      $("status").textContent = `Working… ${steps} step${steps === 1 ? "" : "s"}, ${s} s`;
    }, 500);
    setRunning(true, "Working…");

    try {
      const res = await fetch("/agent/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ database: database.name, question }),
      });
      if (!res.ok) {
        let message = `The request failed (${res.status}).`;
        try {
          message = (await res.json()).error || message;
        } catch (e) {
          /* not JSON */
        }
        $("steps-card").hidden = true;
        clearInterval(tick);
        setRunning(false, message);
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finished = false;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf("\n\n")) >= 0) {
          const item = parseEvent(buffer.slice(0, cut));
          buffer = buffer.slice(cut + 2);
          if (!item) continue;   // a keep-alive comment
          if (item.event === "step") {
            steps += 1;
            drawStep(item.data);
          } else if (item.event === "answer") {
            finished = true;
            drawAnswer(item.data);
          } else if (item.event === "error") {
            finished = true;
            drawAnswer({ ok: false, message: item.data.message, model_calls: 0, tokens: 0, seconds: 0 });
          }
        }
      }
      clearInterval(tick);
      setRunning(false, finished ? "" : "The connection closed before the answer arrived.");
      if (!steps) $("steps-card").hidden = true;
    } catch (e) {
      clearInterval(tick);
      setRunning(false, "The connection failed. Try again.");
    }
  }

  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    ask($("question").value);
  });
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask($("question").value);
    }
  });

  // /agent?q=... asks that question on load, so a question can be shared as a link
  loadDatabases().then(() => {
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) ask(q.slice(0, Number($("question").maxLength) || 300));
  });
})();
