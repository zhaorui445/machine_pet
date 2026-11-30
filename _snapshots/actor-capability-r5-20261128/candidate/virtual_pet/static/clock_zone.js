"use strict";

function normalizeTimeZone(value) {
  const text = String(value ?? "").trim();
  const aliases = new Map([
    ["北京时间", "Asia/Shanghai"],
    ["中国标准时间", "Asia/Shanghai"],
    ["上海时间", "Asia/Shanghai"],
    ["东京时间", "Asia/Tokyo"],
    ["伦敦时间", "Europe/London"],
    ["纽约时间", "America/New_York"],
  ]);
  if (aliases.has(text)) return aliases.get(text);

  const match = text.match(/^(东|西)([0-9零一二三四五六七八九十]{1,3})区$/);
  if (!match) return text;
  const numerals = {零: 0, 一: 1, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9};
  let hours;
  if (/^\d+$/.test(match[2])) hours = Number(match[2]);
  else if (match[2] === "十") hours = 10;
  else if (match[2].startsWith("十")) hours = 10 + numerals[match[2][1]];
  else if (match[2].includes("十")) hours = numerals[match[2][0]] * 10 + (numerals[match[2][2]] || 0);
  else hours = numerals[match[2]];
  if ((match[1] === "东" && hours > 14) || (match[1] === "西" && hours > 12)) return text;
  if (hours === 0) return "Etc/GMT";
  return `Etc/GMT${match[1] === "东" ? "-" : "+"}${hours}`;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {normalizeTimeZone};
}
