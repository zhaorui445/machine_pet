"use strict";
const token = document.querySelector('meta[name="pet-token"]').content;
const labels = {idle: "等你说话", listening: "我在听", thinking: "让我想一想", speaking: "正在回答", happy: "收到你的摸摸头", resting: "休息一会儿", alert: "提醒时间到了", error: "稍后再试一下", disconnected: "正在重新连接"};
let connected = false;
let sending = false;
let revision = 0;
function render(state) {
  const expression = state.expression;
  document.getElementById("screen").dataset.expression = expression;
  document.getElementById("screen").setAttribute("aria-label", "小满表情，" + labels[expression]);
  document.getElementById("expression").textContent = labels[expression];
}
function buttons() {
  document.querySelectorAll("[data-button]").forEach(button => { button.disabled = !connected || sending; });
}
async function poll() {
  const request = ++revision;
  try {
    const response = await fetch("/api/companion/state", {headers: {"X-Pet-Token": token}, signal: AbortSignal.timeout(2000)});
    if (response.status === 403) { location.reload(); return; }
    if (!response.ok) throw new Error("连接中断");
    const state = await response.json();
    if (request !== revision) return;
    connected = true;
    document.getElementById("connection").textContent = "本机已连接";
    render(state);
  } catch {
    if (request !== revision) return;
    connected = false;
    document.getElementById("connection").textContent = "连接中断，正在重试";
    render({expression: "disconnected"});
  } finally { buttons(); setTimeout(poll, 500); }
}
document.querySelectorAll("[data-button]").forEach(button => button.addEventListener("click", async () => {
  sending = true;
  ++revision;
  buttons();
  try {
    const response = await fetch("/api/companion/event", {method: "POST", headers: {"Content-Type": "application/json", "X-Pet-Token": token}, body: JSON.stringify({type: "button", value: button.dataset.button}), signal: AbortSignal.timeout(3000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "按钮操作失败");
    ++revision;
    render(result);
    document.getElementById("feedback").textContent = "已模拟" + button.textContent + "按钮";
  } catch (error) { document.getElementById("feedback").textContent = error.message; }
  finally { sending = false; buttons(); }
}));
document.getElementById("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch { document.getElementById("feedback").textContent = "请使用浏览器全屏功能。"; }
});
document.addEventListener("fullscreenchange", () => { document.getElementById("fullscreen").textContent = document.fullscreenElement ? "退出全屏" : "全屏"; });
buttons();
poll();
