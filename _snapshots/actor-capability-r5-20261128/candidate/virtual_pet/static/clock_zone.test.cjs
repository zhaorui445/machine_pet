const assert = require("node:assert/strict");
const test = require("node:test");
const {normalizeTimeZone} = require("./clock_zone.js");

test("translates Chinese east and west zone labels to valid IANA zones", () => {
  assert.equal(normalizeTimeZone("东四区"), "Etc/GMT-4");
  assert.equal(normalizeTimeZone("西四区"), "Etc/GMT+4");
  assert.equal(normalizeTimeZone("东八区"), "Etc/GMT-8");
  assert.doesNotThrow(() => new Intl.DateTimeFormat("zh-CN", {timeZone: normalizeTimeZone("东四区")}));
});

test("preserves existing named zones and maps common Chinese aliases", () => {
  assert.equal(normalizeTimeZone("Asia/Shanghai"), "Asia/Shanghai");
  assert.equal(normalizeTimeZone("北京时间"), "Asia/Shanghai");
  assert.equal(normalizeTimeZone("东京时间"), "Asia/Tokyo");
});
