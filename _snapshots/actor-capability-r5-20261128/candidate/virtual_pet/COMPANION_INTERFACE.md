# 小满桌面表情接口 V1

原型位于 E:/机器/_snapshots/actor-capability-r5-20261128/candidate/virtual_pet。

## 使用

启动桌面“小满”，点击宠物区域的“打开桌面表情窗口”。也可打开 http://127.0.0.1:8770/companion 。全屏按钮适用于电脑显示器。聊天窗口负责录音、对话和朗读，表情窗口显示同步状态。

互动按钮提供打招呼、摸头、吃点心、逗玩、跳舞、休息和唤醒。摸头显示约 4 秒开心和点头动画，打招呼与逗玩约 5 秒，吃点心约 6 秒，跳舞约 7 秒。点击表情也会触发摸头，鼠标移动会带动视线。休息保留到唤醒或摸头，正在进行的语音和对话优先显示活动状态。提醒表情显示约 4 秒。

## 本机接口

服务监听 127.0.0.1。调用者从 GET /companion 的 pet-token 元标签取得当前服务令牌，后续请求携带 X-Pet-Token。服务重启后需重新获取令牌。POST 请求使用 Content-Type application/json。设备适配程序在电脑本机调用这些接口，未来与开发板的通信由适配程序实现。

GET /api/companion/state 返回当前状态。

```json
{
  "protocol": 1,
  "mode": "simulator",
  "hardware_connected": false,
  "expression": "idle",
  "activity": "idle",
  "resting": false,
  "reaction_id": 0,
  "motion_preview": "none"
}
```

POST /api/companion/event 接收且仅接收 type 和 value 两个字段，成功时返回最新状态。

| type | value | 用途 |
| --- | --- | --- |
| phase | idle, listening, thinking, speaking | 当前活动 |
| button | touch, hello, snack, tease, dance, rest, wake | 电脑端互动及模拟按钮 |
| reaction | happy, alert, error | 短暂表情 |

例如模拟摸头按钮。

```json
{"type":"button","value":"touch"}
```

expression 可能为 idle、listening、thinking、speaking、happy、greeting、eating、playful、dancing、resting、alert、error。motion_preview 对应 nod、wave、chew、wiggle、dance 或 none，仅供动画显示。reaction_id 在新的短暂互动发生时增加，用来区分重复点击和普通轮询，重复互动会重新开始动画。原有接口字段与命令继续可用。模拟器保持 mode 为 simulator，hardware_connected 为 false。

活动阶段在 30 秒后自动回到待机，主聊天窗口在活动期间每 10 秒续期。表情窗口每 500 毫秒轮询，断线时显示重新连接并暂停按钮，恢复后重新读取状态。状态保存在服务进程内，重启后回到待机。重复 rest 和 wake 操作保持同一结果，重复 touch 会刷新短暂动画时间。未知字段和值返回 HTTP 400，缺少有效令牌返回 403。

## 验证

135 项应用与状态机测试通过。浏览器测试覆盖两个窗口同步、七个按钮、语音录入到朗读、提醒、断线恢复以及 360 像素宽度显示。录音采用模拟麦克风和合成中文音频。初版记录位于 E:/机器/data/companion/acceptance，丰富表情后的记录与截图位于 E:/机器/data/companion/expressions-v2。新增测试覆盖视线跟随、直接点击表情、键盘操作、重复动作重播与系统减少动态效果设置。

修改前备份位于 E:/机器/_snapshots/before-companion-prototype-20261129。硬件连接、串口通信和真实舵机动作需在获得设备型号后实现和验收。

丰富表情前的备份位于 E:/机器/_snapshots/before-companion-expressions-20261129。
