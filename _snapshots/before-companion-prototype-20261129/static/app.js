"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="pet-token"]').content;
let state = null, busy = false, initialized = false, editingId = null, toastTimer, motionTimer;
let renderKey = "", listKey = "", lastPollError = false;
let savingSettings = false, stateRequest = 0;
const desktop = new URLSearchParams(location.search).get("desktop") === "1";
const audienceButtons = document.querySelectorAll("[data-audience]");
const networkButtons = document.querySelectorAll("[data-online]");
const audienceNames = {child: "儿童版", adult: "成人版"};
if (desktop) {
  $("brand-name").textContent = "小满";
  $("brand").href = "/?desktop=1";
  document.title = "小满 · 虚拟宠物";
}
const announcedReminders = new Set();
const retryRequests = new Map();

async function api(path, body) {
  const serialized = body === undefined ? undefined : JSON.stringify(body);
  const hasReceipt = /^\/api\/(chat|memory|reminder|timer)(\/|$)/.test(path) && serialized !== undefined;
  const retryKey = hasReceipt ? path + "\n" + serialized : null;
  const headers = {"Content-Type": "application/json", "X-Pet-Token": token};
  if (retryKey !== null) {
    if (!retryRequests.has(retryKey)) retryRequests.set(retryKey, crypto.randomUUID());
    headers["X-Pet-Request"] = retryRequests.get(retryKey);
  }
  const response = await fetch(path, {method: serialized === undefined ? "GET" : "POST", headers, body: serialized});
  const result = await response.json();
  if (retryKey !== null && (response.ok || result.receipt)) {
    retryRequests.delete(retryKey);
  }
  if (!response.ok) throw new Error(result.error || "操作失败，请重试。");
  return result;
}
function notify(text, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").className = "toast" + (error ? " error" : "");
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, error ? 9000 : 5000);
}
function say(text) {
  if (!$("speak").checked || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "zh-CN";
  utterance.rate = 1;
  if (offlineVoice()) {
    const voice = speechSynthesis.getVoices().find(item => item.localService && /^zh(?:[-_]|$)/i.test(item.lang));
    if (!voice) return notify("没有可用的本机中文声音，请检查系统语音设置。", true);
    utterance.voice = voice;
  }
  speechSynthesis.speak(utterance);
}
function offlineVoice() {
  return (desktop || Boolean(state?.model.web_search)) && !state?.settings.online;
}
function animate(kind, text) {
  clearTimeout(motionTimer);
  $("pet-scene").className = "pet-scene " + kind;
  $("pet-bubble").textContent = text;
  motionTimer = setTimeout(() => { $("pet-scene").className = "pet-scene"; $("pet-bubble").textContent = "今天有什么想分享的吗？"; }, 5000);
}
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function action(text, fn) {
  const button = element("button", "", text);
  button.type = "button";
  button.addEventListener("click", () => run(fn));
  return button;
}
async function run(fn) {
  try { await fn(); } catch (error) { notify(error.message || "连接失败，请检查服务是否运行。", true); }
}
async function sendOperation(path, body) {
  const result = await api(path, body);
  notify(result.receipt.reply);
  return result;
}
function renderMessages() {
  const key = JSON.stringify(state.messages);
  if (key === renderKey) return;
  const messages = $("messages");
  const nearBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 90;
  messages.replaceChildren();
  const rows = state.messages.length ? state.messages : [{role:"assistant", content: `你好呀，我是${state.settings.name}。你可以跟我聊聊，也可以把想记住的小事放在这里。`, source: "local"}];
  for (const row of rows) {
    const wrapper = element("div", "message " + row.role);
    if (row.role === "assistant") wrapper.append(element("div", "avatar", "✳"));
    const bubble = element("div", "bubble");
    const lines = row.content.split("\n");
    const canShowSources = row.role === "assistant" && ["web_search", "weather"].includes(row.source);
    for (const [index, line] of lines.entries()) {
      if (index) bubble.append(document.createTextNode("\n"));
      const match = canShowSources && line.match(/^来源：(.+)｜(https:\/\/[^\s]+)$/);
      if (!match) {
        bubble.append(document.createTextNode(line));
        continue;
      }
      const link = element("a", "", "来源：" + match[1]);
      link.href = match[2];
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      bubble.append(link);
    }
    if (row.role === "assistant") bubble.append(element("span", "message-source", {local_dialogue: "本地话题回应", local_plan: "本地条件筛选", qwen: "本地 Qwen", local_model: "本地 v6r5 候选", demo: "离线演示 · 未调用模型", local: "本地处理", web_search: "公开资料查询", weather: "天气预报"}[row.source] || "本地处理"));
    wrapper.append(bubble);
    messages.append(wrapper);
  }
  renderKey = key;
  if (nearBottom || busy || !initialized) messages.scrollTop = messages.scrollHeight;
}
function renderLists(now = Date.now() / 1000) {
  const key = JSON.stringify([state.memories, state.reminders.map(r => [r.id,r.text,r.due,r.acknowledged,r.duration,r.due <= now])]);
  if (key === listKey) return;
  listKey = key;
  $("memory-count").textContent = state.memories.length;
  $("memories").replaceChildren();
  if (!state.memories.length) $("memories").append(element("p", "empty", "还没有小记忆。\n从一件喜欢的事开始吧。"));
  for (const memory of state.memories) {
    const item = element("div", "item");
    item.append(element("p", "", memory.text));
    const buttons = element("div", "item-actions");
    buttons.append(action("修改", () => { editingId = memory.id; $("edit-text").value = memory.text; $("edit-dialog").showModal(); }), action("删除", async () => {
      if (!confirm("删除这条记忆？原聊天记录会保留，需要时可另外清空对话。")) return;
      await sendOperation("/api/memory/delete", {id: memory.id}); await refresh();
    }));
    item.append(buttons); $("memories").append(item);
  }
  $("reminders").replaceChildren();
  if (!state.reminders.length) $("reminders").append(element("p", "empty", "暂无倒计时或提醒"));
  for (const reminder of state.reminders) {
    const due = reminder.due <= now && !reminder.acknowledged;
    const item = element("div", "item" + (due ? " due" : "") + (reminder.acknowledged ? " completed" : ""));
    const status = element("span", due ? "due-label" : "small");
    if (reminder.duration && !due && !reminder.acknowledged) {
      status.dataset.timerDue = reminder.due;
      status.textContent = remainingTime(reminder.due - now);
    } else {
      status.textContent = (reminder.acknowledged ? "已确认 · " : due ? "到时间了 · " : "") + new Date(reminder.due * 1000).toLocaleString("zh-CN", {month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
    }
    item.append(element("p", "", reminder.text), status);
    const buttons = element("div", "item-actions");
    if (due) buttons.append(action("知道了", async () => { await sendOperation("/api/reminder/ack", {id: reminder.id}); await refresh(); }));
    if (reminder.duration && !due && !reminder.acknowledged) {
      buttons.append(action("取消", async () => { await sendOperation("/api/timer/cancel", {id: reminder.id}); await refresh(); }));
    } else {
      buttons.append(action("删除", async () => { if (!confirm("删除这条记录？")) return; await sendOperation("/api/reminder/delete", {id: reminder.id}); await refresh(); }));
    }
    item.append(buttons); $("reminders").append(item);
  }
}
const clockFormat = new Intl.DateTimeFormat("zh-CN", {hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"});
const dateFormat = new Intl.DateTimeFormat("zh-CN", {month:"long", day:"numeric", weekday:"long"});
let timerAudio;
function remainingTime(seconds) {
  const remaining = Math.max(0, Math.ceil(seconds));
  const hours = Math.floor(remaining / 3600);
  const minutes = Math.floor(remaining / 60) % 60;
  const part = n => String(n).padStart(2, "0");
  return "剩余 " + (hours ? part(hours) + ":" : "") + part(minutes) + ":" + part(remaining % 60);
}
function enableTimerAudio() {
  if (!("AudioContext" in window)) return;
  timerAudio ??= new AudioContext();
  if (timerAudio.state === "suspended") timerAudio.resume().catch(() => {});
}
function timerChime() {
  if (timerAudio?.state !== "running") return;
  const note = timerAudio.createOscillator();
  const gain = timerAudio.createGain();
  const start = timerAudio.currentTime;
  note.frequency.value = 740;
  gain.gain.setValueAtTime(0.12, start);
  gain.gain.exponentialRampToValueAtTime(0.001, start + 0.5);
  note.connect(gain).connect(timerAudio.destination);
  note.start(start); note.stop(start + 0.5);
}
function updateClockAndTimers() {
  const date = new Date();
  const zone = normalizeTimeZone($("clock-custom-zone").value.trim() || $("clock-zone").value);
  const options = zone === "local" ? {} : {timeZone: zone};
  $("clock-time").dateTime = date.toISOString();
  try {
    $("clock-time").textContent = new Intl.DateTimeFormat("zh-CN", {...options, hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"}).format(date);
    $("clock-date").textContent = new Intl.DateTimeFormat("zh-CN", {...options, month:"long", day:"numeric", weekday:"long"}).format(date);
  } catch {
    $("clock-time").textContent = "时区无效";
    $("clock-date").textContent = "请检查时区名称，例如 Asia/Shanghai";
  }
  if (!state) return;
  const now = date.getTime() / 1000;
  if (state.reminders.some(r => !r.acknowledged && r.due <= now && !announcedReminders.has(`${r.id}:${r.due}`))) renderLists(now);
  for (const status of document.querySelectorAll("[data-timer-due]")) {
    status.textContent = remainingTime(Number(status.dataset.timerDue) - now);
  }
  for (const reminder of state.reminders) {
    const key = `${reminder.id}:${reminder.due}`;
    if (reminder.acknowledged || reminder.due > now || announcedReminders.has(key)) continue;
    announcedReminders.add(key);
    notify("到时间了：" + reminder.text);
    animate("happy", "到时间了：" + reminder.text);
    if (reminder.duration) timerChime();
    say("提醒你，" + reminder.text);
  }
}
async function refresh() {
  const request = ++stateRequest;
  const nextState = await api("/api/state");
  if (request !== stateRequest) return;
  state = nextState;
  lastPollError = false;
  $("connection").textContent = state.model.configured
    ? (state.model.ready === false ? "◌ 模型正在加载或暂未连接" : "● " + state.model.name) : "○ 离线演示";
  $("connection").className = "badge" + (state.model.configured ? "" : " demo");
  $("mode-note").className = "mode-note" + (state.model.configured ? " connected" : "");
  $("pet-name").textContent = state.settings.name;
  if (!desktop) document.title = state.settings.name + " · 虚拟宠物";
  if (!initialized) {
    $("name").value = state.settings.name;
    for (const option of $("style").options) {
      if (["child", "adult"].includes(option.value)) option.hidden = !state.model.audience_modes;
    }
    const savedStyle = Array.from($("style").options).find(option => option.value === state.settings.style);
    $("style").value = savedStyle && !savedStyle.hidden ? savedStyle.value : "gentle";
    $("send-memory").checked = state.settings.send_memory;
  }
  renderAudience();
  renderMessages(); renderLists();
  updateClockAndTimers();
  initialized = true;
}
function renderAudience() {
  const supported = state.model.audience_modes;
  const dialog = $("audience-dialog");
  const style = state.settings.style;
  const needsChoice = desktop && supported && !Object.hasOwn(audienceNames, style);
  $("audience-modes").hidden = !supported;
  $("network-modes").hidden = !state.model.web_search;
  $("mode-note").textContent = state.model.mode === "qwen"
    ? "本地 Qwen 试聊 · 实体动作未连接"
    : state.model.mode === "local" ? "本地 v6r5 候选 · 实体动作未连接" : "离线演示 · 记忆和提醒可用";
  if (state.model.web_search) {
    const sources = style === "child" ? "NASA 公开航天资料" : state.model.web_search;
    $("mode-note").textContent += state.settings.online ? ` · 可查城市天气和${sources}。` : " · 离线，不发送搜索请求。";
  }
  if (state.model.configured && state.model.ready === false) {
    $("mode-note").textContent += " 模型尚未就绪，时钟、计时和记忆面板可先使用。";
  }
  $("style").hidden = desktop && supported;
  $("style-label").hidden = desktop && supported;
  for (const button of audienceButtons) {
    button.disabled = savingSettings;
    if (button.hasAttribute("aria-pressed")) {
      button.setAttribute("aria-pressed", String(button.dataset.audience === style));
    }
  }
  for (const button of networkButtons) {
    button.disabled = savingSettings;
    button.setAttribute("aria-pressed", String((button.dataset.online === "true") === state.settings.online));
  }
  $("mic").disabled = !recognition;
  $("weather-submit").disabled = !state.model.web_search || !state.settings.online || savingSettings;
  $("weather-note").textContent = state.settings.online && state.model.web_search
    ? "仅发送城市和预报日期，不发送聊天内容或记忆。"
    : "请先切换到联网模式；离线模式不会发送天气查询。";
  if (recognition) {
    $("mic").title = "本机中文语音识别，支持离线";
  }
  if (needsChoice && !dialog.open) dialog.showModal();
  if (!needsChoice && dialog.open) dialog.close();
}
async function saveSettings(changes, modeOnly = false) {
  if (savingSettings) return;
  savingSettings = true;
  renderAudience();
  try {
    if (modeOnly) {
      const result = await api("/api/chat-mode", changes);
      ++stateRequest; // Replies to polls sent before the save may still arrive.
      state.settings = result.settings;
    } else {
      const {settings} = await api("/api/state");
      const payload = {...settings, ...changes};
      await api("/api/settings", payload);
      ++stateRequest;
      state.settings = payload;
    }
    $("style").value = state.settings.style;
    $("audience-error").hidden = true;
    renderKey = "";
  } catch (error) {
    if ($("audience-dialog").open) {
      $("audience-error").textContent = error.message || "保存失败，请重试。";
      $("audience-error").hidden = false;
    }
    throw error;
  } finally {
    savingSettings = false;
    renderAudience();
    renderMessages();
  }
}
for (const button of audienceButtons) {
  button.addEventListener("click", () => run(async () => {
    const style = button.dataset.audience;
    if (!state || savingSettings || state.settings.style === style) return;
    await saveSettings({style}, true);
    notify(`已切换到${audienceNames[style]}${busy ? "，下一条消息生效" : ""}`);
    if (!busy) $("message").focus();
  }));
}
for (const button of networkButtons) {
  button.addEventListener("click", () => run(async () => {
    const online = button.dataset.online === "true";
    if (!state || savingSettings || state.settings.online === online) return;
    if (!online) {
      if (listening) recognition?.abort();
      if ("speechSynthesis" in window) speechSynthesis.cancel();
    }
    await saveSettings({online}, true);
    notify(`已切换到${online ? "联网" : "离线"}模式${busy ? "，下一条消息生效" : ""}`);
    if (!busy) $("message").focus();
  }));
}
$("audience-dialog").addEventListener("cancel", event => event.preventDefault());

async function sendMessage() {
  const text = $("message").value.trim();
  if (!text || busy) return;
  if (savingSettings) return notify("正在切换模式，请稍等。");
  if (listening) return notify("请先停止语音识别，再检查文字并发送。", true);
  enableTimerAudio();
  busy = true;
  $("send").disabled = true; $("message").disabled = true;
  $("thinking").textContent = `${state?.settings.name || "团团"}正在想一想…`;
  $("thinking").hidden = false;
  animate("thinking", "让我想一想…");
  try {
    const result = await api("/api/chat", {text});
    $("message").value = "";
    if (result.receipt && !result.logged) {
      notify(result.receipt.reply, result.receipt.status !== "success");
      say(result.receipt.reply);
      if (result.receipt.status === "success") await refresh().catch(() => {});
      return;
    }
    // The server returns only checked, committed replies. Render them before
    // refreshing the other panels; invalidate polls that began before commit.
    if (Array.isArray(result.messages) && state) {
      ++stateRequest;
      state.messages = result.messages;
      renderMessages();
      void refresh().catch(() => {});
    } else {
      await refresh(); // Compatibility with a service started before this update.
    }
    animate("happy", "我在这里。慢慢来就好。");
    say(result.reply);
  } catch (error) {
    notify(error.message, true);
    animate("", "刚才没连上，可以再试一次。输入已保留。");
  } finally {
    busy = false; $("send").disabled = false; $("message").disabled = false; $("thinking").hidden = true; $("message").focus();
  }
}
$("chat-form").addEventListener("submit", event => { event.preventDefault(); sendMessage(); });
$("message").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); sendMessage(); } });
document.querySelectorAll("[data-message]").forEach(button => button.addEventListener("click", () => { if (!busy) { $("message").value = button.dataset.message; $("message").focus(); } }));
$("pat").addEventListener("click", () => animate("happy", "收到一份温柔，送你一颗小心心 ♡"));
$("play").addEventListener("click", () => animate("happy", "蹦一蹦！今天也要给自己一点快乐。"));
$("rest").addEventListener("click", () => animate("resting", "眯一会儿。你也可以放松一下肩膀。"));
$("settings-form").addEventListener("submit", event => {
  event.preventDefault();
  if (!state || savingSettings) return;
  run(async () => {
    const changes = {name: $("name").value, send_memory: $("send-memory").checked};
    if (!$("style").hidden) changes.style = $("style").value;
    await saveSettings(changes);
    await refresh();
    notify("陪伴方式已保存。");
  });
});
$("memory-form").addEventListener("submit", event => { event.preventDefault(); run(async () => { await sendOperation("/api/memory", {text: $("memory-text").value}); $("memory-text").value = ""; await refresh(); }); });
$("edit-form").addEventListener("submit", event => { event.preventDefault(); run(async () => { await sendOperation("/api/memory", {id: editingId, text: $("edit-text").value}); $("edit-dialog").close(); await refresh(); }); });
$("cancel-edit").addEventListener("click", () => $("edit-dialog").close());
function defaultReminderTime() {
  const date = new Date(Date.now() + 10 * 60000);
  date.setMinutes(date.getMinutes() - date.getTimezoneOffset());
  $("reminder-time").value = date.toISOString().slice(0,16);
}
$("reminder-form").addEventListener("submit", event => { event.preventDefault(); run(async () => { const due = new Date($("reminder-time").value).getTime() / 1000; if (!Number.isFinite(due)) throw new Error("请选择有效的提醒时间。"); await sendOperation("/api/reminder", {text: $("reminder-text").value, due}); $("reminder-text").value = ""; defaultReminderTime(); await refresh(); }); });
$("clear-chat").addEventListener("click", () => run(async () => { if (busy) return notify("请等待当前回复完成。"); if (!confirm("清空本机所有聊天记录？独立保存的记忆和提醒会保留。")) return; await api("/api/messages/clear", {}); await refresh(); }));

let listening = false;
const recognition = navigator.mediaDevices?.getUserMedia ? {abort: cancelVoice} : null;
let voiceSession = null;

function releaseVoice(session) {
  clearTimeout(session.timer);
  session.stream?.getTracks().forEach(track => track.stop());
  session.processor?.disconnect();
  session.source?.disconnect();
  if (session.context && session.context.state !== "closed") session.context.close().catch(() => {});
}
function cancelVoice() {
  const session = voiceSession;
  voiceSession = null;
  if (session) { session.cancelled = true; releaseVoice(session); }
  listening = false;
  $("mic").textContent = "◉ 语音输入";
  $("send").disabled = busy;
}
function voiceWav(chunks, sampleRate) {
  const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const samples = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) { samples.set(chunk, offset); offset += chunk.length; }
  const count = Math.min(480000, Math.floor(length * 16000 / sampleRate));
  const buffer = new ArrayBuffer(44 + count * 2);
  const view = new DataView(buffer);
  const word = (at, value) => { for (let i = 0; i < value.length; i++) view.setUint8(at + i, value.charCodeAt(i)); };
  word(0, "RIFF"); view.setUint32(4, 36 + count * 2, true); word(8, "WAVE");
  word(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  word(36, "data"); view.setUint32(40, count * 2, true);
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * sampleRate / 16000);
    const end = Math.min(length, Math.max(start + 1, Math.floor((i + 1) * sampleRate / 16000)));
    let sum = 0;
    for (let j = start; j < end; j++) sum += samples[j];
    const value = Math.max(-1, Math.min(1, sum / (end - start)));
    view.setInt16(44 + i * 2, value * (value < 0 ? 32768 : 32767), true);
  }
  return buffer;
}
async function stopVoice() {
  const session = voiceSession;
  if (!session || session.processing || !session.context) return;
  session.processing = true;
  releaseVoice(session);
  $("mic").textContent = "… 本机识别中";
  $("voice-note").textContent = "正在本机识别…";
  try {
    const response = await fetch("/api/voice", {method: "POST",
      headers: {"Content-Type": "audio/wav", "X-Pet-Token": token},
      body: voiceWav(session.chunks, session.context.sampleRate), signal: AbortSignal.timeout(60000)});
    const result = await response.json();
    if (session.cancelled) return;
    if (!response.ok) throw new Error(result.error || "语音识别失败，请重试。");
    if (!result.text) throw new Error("没有识别到文字，请靠近麦克风重试。");
    $("message").value = result.text;
    $("message").focus();
    $("voice-note").textContent = "识别完成，请检查文字后点击发送。";
  } catch (error) {
    if (!session.cancelled) { $("voice-note").textContent = error.message; notify(error.message, true); }
  } finally {
    if (voiceSession === session) cancelVoice();
  }
}
$("mic").addEventListener("click", async () => {
  if (busy || savingSettings || !recognition) return;
  if (listening) return stopVoice();
  const session = {chunks: [], frames: 0, cancelled: false};
  voiceSession = session;
  listening = true;
  $("send").disabled = true;
  $("mic").textContent = "… 正在启动";
  try {
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    session.stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1, echoCancellation: true, noiseSuppression: true}});
    if (session.cancelled) { releaseVoice(session); return; }
    session.context = new AudioContext();
    await session.context.resume();
    if (session.cancelled) { releaseVoice(session); return; }
    session.source = session.context.createMediaStreamSource(session.stream);
    session.processor = session.context.createScriptProcessor(4096, 1, 1);
    session.processor.onaudioprocess = event => {
      if (session.processing || session.cancelled) return;
      session.chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      session.frames += event.inputBuffer.length;
      if (session.frames >= session.context.sampleRate * 30) stopVoice();
    };
    session.source.connect(session.processor);
    session.processor.connect(session.context.destination);
    session.timer = setTimeout(stopVoice, 30000);
    $("mic").textContent = "■ 结束录音";
    $("voice-note").textContent = "正在录音，说完请点击结束。最长 30 秒，音频仅在本机处理。";
  } catch (error) {
    if (session.cancelled) return;
    cancelVoice();
    const message = error.name === "NotAllowedError" ? "请允许麦克风权限后重试。" : "无法启动麦克风，请检查设备后重试。";
    $("voice-note").textContent = message;
    notify(message, true);
  }
});
window.addEventListener("pagehide", cancelVoice);
if (!("speechSynthesis" in window)) $("speak").disabled = true;
$("speak").addEventListener("change", () => { if (!$("speak").checked && "speechSynthesis" in window) speechSynthesis.cancel(); });
defaultReminderTime();
$("timer-form").addEventListener("submit", event => {
  event.preventDefault();
  enableTimerAudio();
  run(async () => {
    const seconds = Number($("timer-length").value) * Number($("timer-unit").value);
    if (!Number.isInteger(seconds) || seconds < 1 || seconds > 86400) throw new Error("倒计时请设为 1 秒至 24 小时。");
    await sendOperation("/api/timer", {seconds});
    await refresh();
  });
});
updateClockAndTimers();
setInterval(updateClockAndTimers, 500);
$("clock-zone").addEventListener("change", () => {
  $("clock-custom-zone").value = "";
  updateClockAndTimers();
});
$("clock-custom-zone").addEventListener("input", updateClockAndTimers);
$("clock-form").addEventListener("submit", event => {
  event.preventDefault();
  const date = new Date();
  const rawZone = $("clock-custom-zone").value.trim() || $("clock-zone").value;
  const zone = normalizeTimeZone(rawZone);
  const options = zone === "local" ? {} : {timeZone: zone};
  const label = $("clock-custom-zone").value.trim() || $("clock-zone").selectedOptions[0].textContent;
  try {
    const formatted = new Intl.DateTimeFormat("zh-CN", {...options, year:"numeric", month:"long", day:"numeric", weekday:"long", hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"}).format(date);
    notify(`${label}：${formatted}`);
  } catch {
    notify("没有识别这个时区，请检查名称，例如 Asia/Shanghai 或东四区。", true);
  }
});
$("weather-form").addEventListener("submit", event => {
  event.preventDefault();
  run(async () => {
    const result = await api("/api/weather", {city: $("weather-city").value.trim(), when: $("weather-when").value});
    await refresh();
    notify(result.reply);
  });
});
async function poll() {
  try { await refresh(); }
  catch {
    $("connection").textContent = "● 服务未连接"; $("connection").className = "badge error";
    if (!lastPollError) notify("本地服务未连接，请确认程序仍在运行。如果刚重启过服务，请刷新页面。", true);
    lastPollError = true;
  }
  setTimeout(poll, 2000);
}
poll();
