"use strict";
const token = document.querySelector('meta[name="pet-token"]').content;
const screen = document.getElementById("screen");
const captions = {
  idle: ["今天想玩点什么？", "听着呢，慢慢说。", "准备好啦，来玩吧。"],
  listening: ["耳朵竖起来，我在听。"],
  thinking: ["让我转转小脑袋……"],
  speaking: ["有啦，听我说。"],
  happy: ["嘿嘿，再摸一下。", "收到！送你一颗小心心。", "舒服得眯起眼睛啦。"],
  greeting: ["嗨！挥挥小手。", "见面啦，打个招呼！", "小满到场，挥手！"],
  eating: ["啊呜一口，慢慢嚼。", "咔嚓，是小饼干！", "点心时间到。啊呜！"],
  playful: ["略略略，眨个眼。", "嘿，被你逗到了！", "左晃晃，右晃晃。"],
  dancing: ["一二、一二，跟上节拍！", "摇摇摆摆，跳一小段。", "音乐在小脑袋里响起来啦。"],
  resting: ["呼——眯一小会儿。"],
  alert: ["叮，提醒时间到了！"],
  error: ["刚才卡了一下，再试试。"],
  disconnected: ["正在重新连接……"]
};
const buttonExpressions = {touch: "happy", hello: "greeting", snack: "eating", tease: "playful", dance: "dancing", rest: "resting"};
const controls = [...document.querySelectorAll("[data-button]")];
let connected = false;
let sending = false;
let revision = 0;
let displayedExpression = "";
let displayedReaction = -1;
let currentActivity = "idle";
function render(state) {
  const expression = Object.hasOwn(captions, state.expression) ? state.expression : "idle";
  const reaction = state.reaction_id || 0;
  const previousActivity = currentActivity;
  currentActivity = state.activity || "idle";
  if (previousActivity !== "idle" && currentActivity === "idle") document.getElementById("feedback").textContent = "";
  if (expression !== displayedExpression || reaction !== displayedReaction) {
    // Restart a repeated gesture once, while ordinary polling preserves its animation.
    if (expression === displayedExpression && ["happy", "greeting", "eating", "playful", "dancing"].includes(expression)) {
      screen.dataset.expression = "idle";
      void screen.offsetWidth;
    }
    screen.dataset.expression = expression;
    const choices = captions[expression];
    const caption = choices[reaction % choices.length];
    screen.setAttribute("aria-label", "摸摸小满，" + caption);
    document.getElementById("expression").textContent = caption;
    displayedExpression = expression;
    displayedReaction = reaction;
    controls.forEach(button => button.setAttribute("aria-pressed", String(buttonExpressions[button.dataset.button] === expression)));
  }
}
function buttons() {
  [...controls, screen].forEach(button => { button.disabled = !connected || sending; });
}
async function poll() {
  if (sending) { setTimeout(poll, 500); return; }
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
async function interact(value) {
  if (!connected || sending) return;
  sending = true;
  ++revision;
  buttons();
  try {
    const response = await fetch("/api/companion/event", {method: "POST", headers: {"Content-Type": "application/json", "X-Pet-Token": token}, body: JSON.stringify({type: "button", value}), signal: AbortSignal.timeout(3000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "互动暂时失败，请再试一次。");
    ++revision;
    render(result);
    document.getElementById("feedback").textContent = currentActivity === "idle" ? "" : "正在进行语音或对话，优先显示当前活动。";
  } catch (error) { document.getElementById("feedback").textContent = error.message; }
  finally { sending = false; buttons(); }
}
controls.forEach(button => button.addEventListener("click", () => interact(button.dataset.button)));
screen.addEventListener("click", () => interact("touch"));
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let gazeFrame = 0;
function resetGaze() {
  cancelAnimationFrame(gazeFrame);
  gazeFrame = 0;
  for (const variable of ["--gaze-x", "--gaze-y", "--pupil-x", "--pupil-y"]) screen.style.removeProperty(variable);
}
window.addEventListener("pointermove", event => {
  if (event.pointerType === "touch" || reducedMotion.matches || !connected || ["resting", "disconnected"].includes(displayedExpression)) { resetGaze(); return; }
  cancelAnimationFrame(gazeFrame);
  gazeFrame = requestAnimationFrame(() => {
    const bounds = screen.getBoundingClientRect();
    const x = Math.max(-1, Math.min(1, (event.clientX - bounds.left - bounds.width / 2) / (bounds.width / 2)));
    const y = Math.max(-1, Math.min(1, (event.clientY - bounds.top - bounds.height / 2) / (bounds.height / 2)));
    screen.style.setProperty("--gaze-x", x * 5 + "px");
    screen.style.setProperty("--gaze-y", y * 3 + "px");
    screen.style.setProperty("--pupil-x", x * 7 + "px");
    screen.style.setProperty("--pupil-y", y * 4 + "px");
    gazeFrame = 0;
  });
});
document.documentElement.addEventListener("pointerleave", resetGaze);
window.addEventListener("blur", resetGaze);
reducedMotion.addEventListener("change", resetGaze);
document.getElementById("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch { document.getElementById("feedback").textContent = "请使用浏览器全屏功能。"; }
});
document.addEventListener("fullscreenchange", () => { document.getElementById("fullscreen").textContent = document.fullscreenElement ? "退出全屏" : "全屏"; });
buttons();
poll();
