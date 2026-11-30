"use strict";
window.companion = (() => {
  const activities = new Set();
  let queue = Promise.resolve();
  const token = document.querySelector('meta[name="pet-token"]').content;
  function send(type, value) {
    queue = queue.catch(() => {}).then(async () => {
      const response = await fetch("/api/companion/event", {
        method: "POST", headers: {"Content-Type": "application/json", "X-Pet-Token": token},
        body: JSON.stringify({type, value}), signal: AbortSignal.timeout(3000)
      });
      if (!response.ok) throw new Error("表情服务暂时不可用");
    }).catch(() => {});
    return queue;
  }
  function phase() {
    return ["listening", "thinking", "speaking"].find(value => activities.has(value)) || "idle";
  }
  setInterval(() => { if (activities.size) send("phase", phase()); }, 10000);
  return {
    activity(name, active) {
      if (active) activities.add(name); else activities.delete(name);
      return send("phase", phase());
    },
    reaction(value) { return send("reaction", value); },
    button(value) { return send("button", value); }
  };
})();
