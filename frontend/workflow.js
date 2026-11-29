(() => {
  "use strict";
  App.initNav();
  const canvas = document.getElementById("graph");
  const ctx = canvas.getContext("2d");
  const status = document.getElementById("status");
  const buttons = [...document.querySelectorAll("header button")];
  let nodes = [];
  let links = [];
  let scale = 1;
  let offsetX = 0;
  let offsetY = 0;
  let drag = null;

  function fromWorkflow(graph) {
    nodes = graph.nodes
      .filter(node => node && node.id != null && Number.isFinite(node.pos?.[0]) && Number.isFinite(node.pos?.[1]))
      .map(node => {
        const [x, y] = node.pos;
        const width = Number(node.size?.[0]) || 190;
        const height = Number(node.size?.[1]) || 94;
        return {
          id: String(node.id), x, y, width: Math.max(140, width), height: Math.max(48, height),
          title: node.title || node.type, inputs: node.inputs || [],
        };
      });
    links = (graph.links || []).map(link => Array.isArray(link)
      ? link.slice(1, 5)
      : [link.origin_id, link.origin_slot, link.target_id, link.target_slot]);
  }

  function fromPrompt(graph) {
    const order = new Map();
    const visiting = new Set();
    const rows = new Map();
    function column(id) {
      if (order.has(id)) return order.get(id);
      if (visiting.has(id)) return 0;
      visiting.add(id);
      let depth = 0;
      for (const value of Object.values(graph[id].inputs || {})) {
        if (isLink(value)) depth = Math.max(depth, column(String(value[0])) + 1);
      }
      visiting.delete(id);
      order.set(id, depth);
      return depth;
    }
    function isLink(value) {
      return Array.isArray(value) && value.length === 2 && Object.hasOwn(graph, String(value[0]));
    }
    nodes = Object.entries(graph).map(([id, node]) => {
      const depth = column(id);
      const y = rows.get(depth) || 0;
      const keys = Object.keys(node.inputs || {});
      const height = Math.max(70, 40 + keys.length * 16);
      rows.set(depth, y + height + 28);
      keys.forEach((key, slot) => {
        const value = node.inputs[key];
        if (isLink(value)) links.push([value[0], value[1], id, slot]);
      });
      return { id, x: depth * 255, y, width: 205, height, title: node._meta?.title || node.class_type, inputs: keys.map(name => ({ name })) };
    });
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const colors = getComputedStyle(document.body);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = colors.getPropertyValue("--bg") || "#161b24";
    ctx.fillRect(0, 0, width, height);
    ctx.translate(offsetX, offsetY);
    ctx.scale(scale, scale);
    const byId = new Map(nodes.map(node => [node.id, node]));
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#688bbc";
    for (const [fromId, output, toId, input] of links) {
      const from = byId.get(String(fromId));
      const to = byId.get(String(toId));
      if (!from || !to) continue;
      const x0 = from.x + from.width;
      const y0 = Math.min(from.y + from.height - 8, from.y + 35 + (Number(output) || 0) * 16);
      const y1 = Math.min(to.y + to.height - 8, to.y + 35 + (Number(input) || 0) * 16);
      const curve = Math.max(32, Math.abs(to.x - x0) * 0.46);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(x0 + curve, y0, to.x - curve, y1, to.x, y1);
      ctx.stroke();
    }
    for (const node of nodes) {
      const { x, y, width, height } = node;
      ctx.fillStyle = "#202938";
      ctx.fillRect(x, y, width, height);
      ctx.fillStyle = "#354662";
      ctx.fillRect(x, y, width, 24);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 13px system-ui";
      ctx.fillText(String(node.title || node.id), x + 9, y + 17, width - 18);
      ctx.fillStyle = "#adbdd0";
      ctx.font = "11px system-ui";
      node.inputs.slice(0, Math.max(0, Math.floor((height - 25) / 16))).forEach((input, index) => {
        ctx.fillText(String(input.name || ""), x + 9, y + 39 + index * 16, width - 18);
      });
    }
  }

  function fit() {
    if (!nodes.length) return;
    const minX = Math.min(...nodes.map(node => node.x));
    const minY = Math.min(...nodes.map(node => node.y));
    const width = Math.max(...nodes.map(node => node.x + node.width)) - minX;
    const height = Math.max(...nodes.map(node => node.y + node.height)) - minY;
    scale = Math.min(1.2, Math.max(0.03, Math.min((canvas.clientWidth - 48) / width, (canvas.clientHeight - 48) / height)));
    offsetX = (canvas.clientWidth - width * scale) / 2 - minX * scale;
    offsetY = (canvas.clientHeight - height * scale) / 2 - minY * scale;
    draw();
  }

  function zoom(factor, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
    const next = Math.max(0.03, Math.min(4, scale * factor));
    offsetX = x - (x - offsetX) * next / scale;
    offsetY = y - (y - offsetY) * next / scale;
    scale = next;
    draw();
  }

  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    zoom(event.deltaY > 0 ? 0.87 : 1.15, event.offsetX, event.offsetY);
  }, { passive: false });
  canvas.addEventListener("pointerdown", event => {
    canvas.setPointerCapture(event.pointerId);
    drag = [event.clientX - offsetX, event.clientY - offsetY];
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag) return;
    offsetX = event.clientX - drag[0];
    offsetY = event.clientY - drag[1];
    draw();
  });
  canvas.addEventListener("lostpointercapture", () => { drag = null; });
  document.getElementById("fit").onclick = fit;
  document.getElementById("zoom-in").onclick = () => zoom(1.25);
  document.getElementById("zoom-out").onclick = () => zoom(0.8);
  window.addEventListener("resize", () => { if (nodes.length) draw(); });

  async function load() {
    const id = new URLSearchParams(location.search).get("id");
    if (!id || !/^\d+$/.test(id)) throw new Error("无效的图片编号");
    const response = await fetch(`api/images/${id}/workflow`);
    if (!response.ok) throw new Error(response.status === 404 ? "这张图片没有可预览的工作流" : "无法读取工作流");
    const { name, workflow, promptGraph } = await response.json();
    document.getElementById("filename").textContent = name;
    const graph = workflow ? JSON.parse(workflow) : null;
    const useWorkflow = Array.isArray(graph?.nodes) && graph.nodes.length > 0;
    if (useWorkflow) fromWorkflow(graph);
    else if (promptGraph) fromPrompt(JSON.parse(promptGraph));
    if (!nodes.length) throw new Error("这张图片没有可预览的节点图");
    const raw = useWorkflow ? workflow : promptGraph;
    document.getElementById("download").onclick = () => {
      const url = URL.createObjectURL(new Blob([raw], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = name.replace(/\.[^.]+$/, "") + "_workflow.json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    buttons.forEach(button => { button.disabled = false; });
    status.hidden = true;
    canvas.hidden = false;
    fit();
  }
  load().catch(error => { status.textContent = error.message; });
})();
