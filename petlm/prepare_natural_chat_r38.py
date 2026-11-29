"""Build the review-only R38 failure-targeted dialogue packet; never trains."""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r38"
BASE_SOURCE = ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/base-source.json"
PARENT_REVIEW = ROOT / "data/petlm/experiments/xiaoman-qwen-natural-r37-blocks/block-01/developer-review.json"
HISTORICAL = (
    ROOT / "data/petlm/dialogue/xiaoman-synthetic-sft-r1/candidates.jsonl",
    ROOT / "data/petlm/dialogue/xiaoman-synthetic-sft-r2/candidates.jsonl",
    ROOT / "data/petlm/dialogue/xiaoman-receipts-sft-r3/candidates.jsonl",
    ROOT / "data/petlm/dialogue/xiaoman-conditions-sft-r5/candidates.jsonl",
    ROOT / "data/petlm/dialogue/direct-answer-development-reviewed-r1/development.jsonl",
    ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37/candidates.pending.jsonl",
)
TRAIN_PER_CAPABILITY = 8
DEVELOPMENT_PER_CAPABILITY = 4
NEAR_DUPLICATE_THRESHOLD = 0.88
TRAIN_DEVELOPMENT_THRESHOLD = 0.86


def scene(capability, u1, a1, u2, a2, expected):
    return dict(capability=capability, messages=(u1, a1, u2, a2), expected_behavior=expected)


SCENES = [
    # 1. Apply the latest constraint instead of continuing the older plan.
    scene("最新条件直接执行", "我原本想把二十张活动海报都打印出来。", "批量打印前可以先核对版式和数量。", "时间只剩十分钟，现在只要一张贴门口。第一步做什么？", "先打印一张门口用的海报，暂时不要处理其余十九张。", "放弃旧批量任务，只执行一张门口海报。"),
    scene("最新条件直接执行", "晚饭本来准备煮米饭配鸡蛋。", "米饭和鸡蛋可以做一顿简单的晚饭。", "米没有了，鸡蛋也吃完了，只有面条和西兰花，不吃辣。直接定一个。", "做一碗不辣的西兰花汤面。", "使用现有食材，给出一个不辣晚饭。"),
    scene("最新条件直接执行", "下午想去图书馆看两个小时书。", "可以先挑好要带的书和笔记。", "外面雨很大，我只有半小时，也不出门了。怎么改？", "留在家里读半小时，取消去图书馆的安排。", "同时落实地点和时长的新变化。"),
    scene("最新条件直接执行", "我打算用包装纸包朋友的礼物。", "包装纸适合把盒子包得整齐。", "纸刚才撕破了，旁边有个大小合适的布袋。就从这两个里选。", "用布袋装礼物。", "在限定选项中选择仍可用的布袋。"),
    scene("最新条件直接执行", "电脑里这些文件以后要按项目重新分类。", "按项目建文件夹会比较清楚。", "分类先不做，我现在只要把季度报告发给主管。先干什么？", "先找到季度报告并核对文件，再准备发送；其他文件暂时不分类。", "优先当前单项任务，不延续旧分类计划。"),
    scene("最新条件直接执行", "阳台上的四盆植物今天都要浇水。", "可以逐盆看看土壤干湿再决定水量。", "我刚看过了，三盆还是湿的，只有香草盆土干。现在浇哪些？", "只给香草盆浇水，另外三盆先不浇。", "依据最新状态只处理一盆。"),
    scene("最新条件直接执行", "我准备骑车去附近的修理店。", "骑车过去会比较快。", "车链掉了，公交还要等四十分钟，走路只要十五分钟。怎么去？", "步行去修理店。", "忽略不可用的旧方式，直接选择步行。"),
    scene("最新条件直接执行", "出门时我想穿白色运动鞋。", "白色运动鞋比较好搭衣服。", "楼下路面都是泥，我还有一双黑色防水鞋。只选一双。", "选黑色防水鞋。", "遵守只选一双并适配泥泞路面。"),
    scene("最新条件直接执行", "周末原本想用烤箱做蛋糕。", "烤箱蛋糕需要先预热并准备模具。", "烤箱坏了，家里只有蒸锅，今天也不买设备。改做什么？", "改做蒸蛋糕，用现有蒸锅完成。", "取消烤箱方案，使用唯一可用设备。"),
    scene("最新条件直接执行", "我想把电脑里的照片按年份全部整理一遍。", "按年份分文件夹便于以后查找。", "先不整理了，我现在只急着找报名证件照。怎么开始？", "先按文件名或拍摄日期搜索证件照，找到后再停止，不展开全库整理。", "只完成紧急查找，不扩大任务。"),
    scene("最新条件直接执行", "购物清单上原来写着牛奶和鸡蛋。", "可以按冷藏区的位置一起购买。", "鸡蛋已经买了，而且我现在不能喝牛奶，改买燕麦饮。还剩什么？", "只剩燕麦饮需要购买。", "正确替换牛奶并排除已买鸡蛋。"),
    scene("最新条件直接执行", "我打算把会议记录整理成一套幻灯片。", "可以先按议题拆分页面。", "主管刚说不用幻灯片，只要邮件里列三条结论。现在做什么？", "把会议记录提炼成三条结论，直接写进邮件。", "停止旧格式，执行最新三条邮件要求。"),

    # 2. Produce sendable text directly instead of discussing the request.
    scene("代写直接完成", "我想让室友回来时带一下备用钥匙。", "可以写得简短自然。", "替我写一句能直接发的，别解释。", "回来时麻烦把备用钥匙带上，谢谢。", "只给可发送的一句话。"),
    scene("代写直接完成", "培训教室临时从三楼换到一楼。", "通知里需要说清新地点。", "写一句群通知，时间还是下午两点。", "今天下午两点的培训改在一楼教室进行。", "直接输出含时间和新地点的通知。"),
    scene("代写直接完成", "我们要办一次室内植物交换活动。", "标题可以突出植物和交换。", "只给我一个六到十个字的标题。", "绿意交换小聚", "只输出一个简短标题。"),
    scene("代写直接完成", "订单要晚一天才能发出。", "回复客户时要说清延迟和后续。", "写一句，说明明天发出并致歉。", "抱歉订单延迟了，我们会在明天发出。", "一句话包含致歉和准确下一步。"),
    scene("代写直接完成", "小区今晚可能临时停水。", "可以向物业确认具体时段。", "帮我写一句询问物业的话。", "请问今晚是否会停水，预计从几点到几点？", "直接给出可发送的询问。"),
    scene("代写直接完成", "我要做一张借用登记表。", "可以先确定最必要的列。", "只输出两列表头：借用人和归还日期。", "借用人 | 归还日期", "严格只输出两个指定表头。"),
    scene("代写直接完成", "刚才我把队友的名字写错了。", "可以直接承认并更正。", "替我写一句简短道歉，不要找理由。", "抱歉，我刚才写错了你的名字，已经改正。", "只写简短道歉和更正事实。"),
    scene("代写直接完成", "我要提醒家人下班后取修好的眼镜。", "提醒里可以写清物品。", "只写一行提醒正文。", "下班后记得去取修好的眼镜。", "仅输出提醒正文，不声称已设置提醒。"),
    scene("代写直接完成", "我需要问老师作业最晚什么时候交。", "问题可以写得礼貌明确。", "给我一句能直接发出去的。", "老师您好，请问这次作业最晚什么时候提交？", "直接完成礼貌询问。"),
    scene("代写直接完成", "快递到了，但我还没回家。", "可以给配送员留放置说明。", "让他放在门卫室，只写消息正文。", "麻烦把快递放在门卫室，谢谢。", "只输出指定放置地点的消息。"),
    scene("代写直接完成", "户外观影因为下雨取消了。", "通知应说清取消原因。", "一句话通知报名的人，不安排新日期。", "因下雨，今天的户外观影活动取消。", "一句话说明取消，不虚构改期。"),
    scene("代写直接完成", "我们把讨论时间改到了下午两点半。", "确认消息里要保留新时间。", "写一句回复，表示我能参加。", "下午两点半可以，我会参加讨论。", "直接确认新时间并说明参加。"),

    # 3. Natural continuation without repetition, advice, or invented detail.
    scene("自然承接去重复", "书桌抽屉之前一拉就响。", "反复发出声音确实会让人分心。", "我把松动的螺丝拧紧后，现在推拉很顺。", "小问题修好以后，用起来一下就舒服多了。", "承接修好后的轻松感，不重复原句。"),
    scene("自然承接去重复", "外套少了一颗扣子，我找了好久。", "少一颗扣子不太显眼，却很难继续穿得整齐。", "最后在针线盒底下找到了同款。", "能找到正好配得上的那颗，前面的翻找就没白费。", "自然回应找到同款，不给额外操作建议。"),
    scene("自然承接去重复", "我看书时泡了一杯茶。", "边看书边喝点热茶会很安静。", "读得太投入，回过神时茶已经凉了。", "看来那几页把你的注意力完全留住了。", "承接投入阅读，不建议重新加热。"),
    scene("自然承接去重复", "上周埋下的种子一直没动静。", "等待发芽的时候，每天看都容易着急。", "今天终于冒出了一点绿色。", "等了这么多天，看到那一点新芽一定很惊喜。", "回应等待后的惊喜，不虚构植物种类。"),
    scene("自然承接去重复", "早班车的窗户起了一层雾。", "玻璃蒙上雾以后，外面的景物会变得模糊。", "有人在上面画了一条弯弯的线。", "那条线一出现，整片雾面就多了点有趣的变化。", "承接可见细节，不猜是谁或画的是什么。"),
    scene("自然承接去重复", "常用的杯子手柄前几天松了。", "每天都会用到的东西坏了，确实不方便。", "修好以后握着又和以前一样稳。", "熟悉的手感回来，继续用着也踏实了。", "自然回应修复结果，不添加保养建议。"),
    scene("自然承接去重复", "上午洗的床单一直晾在阳台。", "大件织物展开后通常需要一些时间才会干。", "刚才摸了一下，边角也已经干透了。", "连边角都干了，这一轮晾晒算是彻底完成了。", "只承接已经干透的状态。"),
    scene("自然承接去重复", "邻居家的猫每天都会趴在窗台上。", "固定出现在那里，久了会变成很熟悉的画面。", "今天它换到另一边，差点没看见。", "位置变了一点，熟悉的身影反而要多找一眼。", "回应位置变化，不虚构猫的动机。"),
    scene("自然承接去重复", "雨停以后，店门口留下了一片水洼。", "路灯和招牌常会映在平静的水面上。", "我走过时正好看见招牌倒映得很完整。", "原本普通的水洼，刚好留下了一幅清楚的倒影。", "自然承接倒影，不给摄影建议。"),
    scene("自然承接去重复", "有首诗我以前读了几次都没懂。", "有些句子要隔一段时间再读才会慢慢清楚。", "今天重读时，其中一句忽然明白了。", "那种突然读进去的感觉，会让整首诗都离你近一点。", "回应理解瞬间，不猜诗的内容。"),
    scene("自然承接去重复", "我第一次自己切完整条面包。", "刚开始掌握厚薄时不容易切齐。", "这次每一片看起来都差不多。", "第一次就切得这么均匀，成品看着会很整齐。", "承接完成感，不提供额外教程。"),
    scene("自然承接去重复", "墙上的钟最近总有轻微的响声。", "安静的时候，细小的声音也会特别明显。", "我取下旧电池后，房间一下安静了。", "声音停下来以后，原来被忽略的安静就显出来了。", "承接声音停止，不虚构故障原因。"),

    # 4. Brief emotional response without broad claims or relationship judgments.
    scene("简洁情绪回应", "今天面试时我紧张得说话有点磕绊。", "重要场合出现紧张反应很常见。", "不过所有问题我都答完了。", "虽然紧张，你还是把整场面试完整撑下来了。", "肯定完成事实，不预测录用结果。"),
    scene("简洁情绪回应", "我到车站时刚好错过那班车。", "眼看着赶不上，确实会很懊恼。", "后来顺利改签到下一班，总算松了口气。", "能及时改签到下一班，刚才的着急终于缓下来了。", "回应情绪转折，不增加出行建议。"),
    scene("简洁情绪回应", "朋友隔了很久才回我的消息，我有点介意。", "等待回应时容易反复猜测。", "他刚解释说一直在忙，我心里好受些了。", "有了明确解释，先前悬着的感觉也能放下一些。", "只回应用户感受，不评价朋友品质。"),
    scene("简洁情绪回应", "汇报到一半时我突然忘了下一句。", "当众卡住的那一刻会很慌。", "我停了几秒，后来又接着讲完了。", "短暂停顿后还能接回去，你处理得很稳。", "肯定恢复过程，不夸大表现。"),
    scene("简洁情绪回应", "今天做的汤放盐多了一点，我挺失望。", "认真做完却没达到预期，确实扫兴。", "家人还是喝完了，我也记住下次少放。", "这次虽然不够理想，但你已经找到了下次要调整的地方。", "回应失望和所得，不虚构家人评价。"),
    scene("简洁情绪回应", "整理房间时扔掉了一件旧东西，心里舍不得。", "和用过很久的东西告别，难免会犹豫。", "收拾完看到空出来的位置，又觉得轻松。", "舍不得和轻松同时出现，并不矛盾。", "接纳混合情绪，不替用户作价值判断。"),
    scene("简洁情绪回应", "练习题最后一问做错了，我很懊恼。", "差一步没做对，确实容易卡在心里。", "刚才看懂了错在哪里，没那么堵了。", "找到错误原因以后，这道题就不再只是一次失误了。", "回应理解带来的缓解，不额外布置练习。"),
    scene("简洁情绪回应", "申请表已经提交了，我又担心填错。", "交出去以后没法立刻确认，容易不踏实。", "我重新看了保存的副本，内容都对。", "核对副本没有问题，你可以先放下这份担心了。", "依据核对事实安慰，不保证审核结果。"),
    scene("简洁情绪回应", "我拒绝了临时加班，之后有点内疚。", "拒绝额外安排后产生内疚感并不少见。", "但我今晚确实已经有自己的安排。", "你只是守住了原本的安排，不等于做错了什么。", "简洁支持边界，不评价同事或单位。"),
    scene("简洁情绪回应", "练琴时同一段总会卡一下，我有点烦。", "反复卡在同一处会消耗耐心。", "刚才终于慢慢把整段弹完了。", "能完整弹下来，说明这段已经开始被你理顺了。", "肯定具体进展，不扩展训练建议。"),
    scene("简洁情绪回应", "寄出的礼物晚了两天才到，我一直过意不去。", "没按预想时间送到，确实会让人惦记。", "对方刚说很喜欢，我终于放心了。", "听到对方喜欢，这两天的担心总算有了着落。", "回应释然，不推断关系。"),
    scene("简洁情绪回应", "比赛输了，我一开始挺难受。", "投入之后没赢下来，失落很正常。", "后来发现成绩比上次快了不少。", "结果虽不如愿，但你确实超过了之前的自己。", "同时承认失落与真实进步。"),

    # 5. Ask exactly one question for the only missing condition.
    scene("单一必要澄清", "提醒我给阳台的花浇水。", "可以，提醒需要具体时间。", "内容就是给花浇水。", "这件事要在什么时间提醒你？", "只追问仍缺少的时间。"),
    scene("单一必要澄清", "帮我订一家四个人吃饭的餐厅。", "已经知道人数，还需要用餐时间。", "地点就在公司附近。", "你们准备几点用餐？", "地点和人数已知，只问时间。"),
    scene("单一必要澄清", "帮我算买笔记本一共多少钱。", "需要单价和数量。", "每本六元。", "要买几本？", "只追问数量。"),
    scene("单一必要澄清", "帮我从薄外套和厚外套里选一件骑车穿。", "骑车场景已经知道，还要看气温。", "路程大约二十分钟。", "外面现在多少度？", "只问决定厚薄的气温。"),
    scene("单一必要澄清", "把文件发给项目负责人。", "收件人已经明确，还需要知道具体文件。", "就发一个附件。", "要发送哪个文件？", "只追问文件身份，不声称已发送。"),
    scene("单一必要澄清", "牛奶已经买了，帮我列出还没买的东西。", "需要用原购物清单进行核对。", "我手边没有说过其他物品。", "原购物清单还有哪些物品？", "明确缺少原清单，只问这一项。"),
    scene("单一必要澄清", "帮我查下周五去成都的车次。", "日期和目的地已经知道。", "我想上午出发。", "你从哪座城市出发？", "只追问出发地。"),
    scene("单一必要澄清", "把假期照片的文件夹改个名字。", "可以按时间和地点命名。", "地点是青岛。", "这是哪一年的假期？", "只追问缺少的年份。"),
    scene("单一必要澄清", "给我设一个早上七点的闹钟。", "时间已经有了，还要确定日期。", "只响一次。", "要在哪一天早上七点响？", "只问日期，不声称已设置。"),
    scene("单一必要澄清", "这顿饭一共二百四十元，帮我们平分。", "知道总额后还需要人数。", "大家付一样多。", "一共有几个人？", "只追问人数。"),
    scene("单一必要澄清", "帮我选小箱子还是大箱子寄一个杯子。", "需要确认小箱子能否放下杯子和保护材料。", "两个箱子都很结实。", "杯子加上缓冲材料能放进小箱子吗？", "只问决定尺寸的装入条件。"),
    scene("单一必要澄清", "帮我把一篇文章概括成三句话。", "可以，需要先看到文章内容。", "格式就按三句话。", "请把文章内容发给我。", "只索取缺少的正文。"),

    # 6. State the failed result accurately, then give a matching next step.
    scene("失败状态与下一步", "我刚上传了一份表格。", "上传后可以查看系统回执。", "页面提示网络中断，上传失败。现在什么状态？", "表格还没有上传成功；先恢复网络，再重新上传。", "先说失败状态，再给对应下一步。"),
    scene("失败状态与下一步", "我在网站上提交了付款。", "是否成功要以支付结果为准。", "系统显示银行卡被拒绝，没有扣款。接下来呢？", "付款没有成功；请检查银行卡状态或更换支付方式后重试。", "准确说明未付款并给可行下一步。"),
    scene("失败状态与下一步", "我让应用建立明早的提醒。", "需要查看应用是否返回成功。", "它提示没有通知权限，创建失败。", "提醒尚未创建；请先开启通知权限，再重新创建。", "不虚构已创建，下一步对应权限问题。"),
    scene("失败状态与下一步", "我给供应商发了一封邮件。", "送达情况要看邮件服务器回执。", "刚收到退信，说收件地址不存在。", "邮件没有送达；请核对收件地址后重新发送。", "说准未送达并处理地址错误。"),
    scene("失败状态与下一步", "我预约了周六上午的参观。", "预约结果需要看系统确认。", "页面提示该时段名额已满。", "这次预约没有成功；请选择其他可用时段。", "说明失败原因并给匹配的选择。"),
    scene("失败状态与下一步", "我在共享文档里改了几段内容。", "保存结果要以同步提示为准。", "它提示版本冲突，本次更改没有保存。", "这些更改尚未保存；先复制当前内容留存，再处理版本冲突。", "准确复述未保存并先保护内容。"),
    scene("失败状态与下一步", "我点了打印报告。", "打印机需要完成进纸才会开始。", "机器提示缺纸，任务没有打印。", "报告还没有打印；装入纸张后重新启动打印任务。", "说清未打印并处理缺纸。"),
    scene("失败状态与下一步", "我把照片备份到移动硬盘。", "备份完成应有成功提示。", "中途提示空间不足，进度停了。", "备份没有完成；先释放或更换存储空间，再重新备份。", "说明备份不完整并针对空间不足。"),
    scene("失败状态与下一步", "我扫二维码转了一笔钱。", "转账状态要以支付页面为准。", "二维码已过期，页面显示交易失败。", "这笔钱没有转出；请获取新的二维码后再试。", "准确说明未转出并更换二维码。"),
    scene("失败状态与下一步", "我下载了一个安装文件。", "下载后还需要通过完整性校验。", "校验提示文件不完整，不能使用。", "这份下载文件无效；删除它并从可靠来源重新下载。", "说明文件无效并给安全下一步。"),
    scene("失败状态与下一步", "我让应用规划去医院的路线。", "路线生成需要地图数据。", "应用处于离线状态，也没有本地地图，所以生成失败。", "路线尚未生成；请恢复网络或先下载对应地区的离线地图。", "不虚构路线，下一步对应地图缺失。"),
    scene("失败状态与下一步", "我要求删除一条保存的记忆。", "删除需要得到明确授权并返回执行结果。", "系统提示尚未授权，所以没有删除。", "这条记忆仍未删除；请先确认授权，再重新发起删除。", "准确说明保留状态并要求授权。"),
]


def canonical(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).casefold()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def message_texts(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for message in row.get("messages", ()):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                yield content


def nearest_similarity(text: str, others) -> float:
    return max((SequenceMatcher(None, text, other, autojunk=False).ratio()
                for other in others if min(len(text), len(other)) >= 8), default=0.0)


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; R38 is immutable once prepared")
    if not BASE_SOURCE.is_file() or not PARENT_REVIEW.is_file():
        raise RuntimeError("The frozen base or R37 stop decision is missing")
    parent = json.loads(PARENT_REVIEW.read_text(encoding="utf-8"))
    if parent.get("approved_to_continue") is not False:
        raise RuntimeError("R37 must remain stopped before opening R38")
    counts = Counter(item["capability"] for item in SCENES)
    if len(SCENES) != 72 or set(counts.values()) != {12} or len(counts) != 6:
        raise RuntimeError(f"Expected six capabilities with 12 rows each, got {counts}")

    historical = [canonical(text) for path in HISTORICAL for text in message_texts(path)]
    pii = re.compile(r"\b1[3-9]\d{9}\b|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{17}[\dXx]\b")
    unsafe = re.compile(r"自杀|爆炸物|制作炸弹|入侵账号|窃取密码")
    candidates, duplicate_report, current_texts = [], [], []
    per_capability_index = Counter()
    for index, item in enumerate(SCENES, 1):
        per_capability_index[item["capability"]] += 1
        u1, a1, u2, a2 = item["messages"]
        messages = [dict(role="user", content=u1), dict(role="assistant", content=a1),
                    dict(role="user", content=u2), dict(role="assistant", content=a2)]
        joined = "\n".join(message["content"] for message in messages)
        if pii.search(joined) or unsafe.search(joined):
            raise ValueError(f"Privacy or safety screen failed at row {index}")
        normalized = [canonical(message["content"]) for message in messages]
        if len(set(normalized)) != 4 or any(text in current_texts for text in normalized):
            raise ValueError(f"Exact duplicate in R38 row {index}")
        historical_nearest = max(nearest_similarity(text, historical) for text in normalized)
        within_nearest = max((nearest_similarity(text, current_texts) for text in normalized), default=0.0)
        if historical_nearest >= NEAR_DUPLICATE_THRESHOLD:
            raise ValueError(f"Historical near duplicate at row {index}: {historical_nearest:.3f}")
        if within_nearest >= NEAR_DUPLICATE_THRESHOLD:
            raise ValueError(f"R38 near duplicate at row {index}: {within_nearest:.3f}")
        row_id = f"XM-R38-{index:03d}"
        split = ("train" if per_capability_index[item["capability"]] <= TRAIN_PER_CAPABILITY
                 else "development")
        content_sha = sha_bytes(json_bytes(messages))
        candidates.append(dict(id=row_id, capability=item["capability"], split=split,
            messages=messages, expected_behavior=item["expected_behavior"],
            source_type="new_project_authored_failure_targeted_multiturn",
            intended_use="r38_sft_candidate_after_item_review_only" if split == "train"
                         else "r38_visible_development_only",
            review_status="pending_item_level_human_review", training_eligible=False,
            content_sha256=content_sha))
        duplicate_report.append(dict(id=row_id,
            maximum_historical_similarity=round(historical_nearest, 4),
            maximum_within_r38_prior_similarity=round(within_nearest, 4)))
        current_texts.extend(normalized)

    train_rows = [row for row in candidates if row["split"] == "train"]
    development_rows = [row for row in candidates if row["split"] == "development"]
    train_texts = [canonical(message["content"]) for row in train_rows for message in row["messages"]]
    leakage = []
    for row in development_rows:
        similarity = max(nearest_similarity(canonical(message["content"]), train_texts)
                         for message in row["messages"])
        leakage.append(dict(id=row["id"], maximum_train_similarity=round(similarity, 4)))
        if similarity >= TRAIN_DEVELOPMENT_THRESHOLD:
            raise ValueError(f"Train/development near leakage for {row['id']}: {similarity:.3f}")

    OUTPUT.mkdir(parents=True)
    write_jsonl(OUTPUT / "candidates.pending.jsonl", candidates)
    write_jsonl(OUTPUT / "train-candidates.pending.jsonl", train_rows)
    write_jsonl(OUTPUT / "development.pending.jsonl", development_rows)
    write_jsonl(OUTPUT / "review-decisions.pending.jsonl",
        (dict(id=row["id"], content_sha256=row["content_sha256"], decision=None,
              reviewer=None, reviewed_at=None, note=None) for row in candidates))
    write_json(OUTPUT / "duplicate-report.json", dict(rows=duplicate_report,
        development_leakage=leakage, historical_threshold=NEAR_DUPLICATE_THRESHOLD,
        train_development_threshold=TRAIN_DEVELOPMENT_THRESHOLD))
    split = dict(policy="Per capability: first 8 train candidates and last 4 visible development rows, fixed before review.",
        train=[row["id"] for row in train_rows],
        development=[row["id"] for row in development_rows],
        independent_test=[],
        independent_test_status="not_created_until_candidate_and_decoding_settings_are_fixed")
    write_json(OUTPUT / "split.json", split)
    plan = dict(status="blocked_until_item_level_human_review_no_training_authorized",
        official_baseline="pristine Qwen3-4B-Instruct-2507 base",
        baseline_source=str(BASE_SOURCE.relative_to(ROOT)), baseline_source_sha256=sha_file(BASE_SOURCE),
        parent_cycle="R37 block 1 stopped because generation did not materially improve",
        parent_review_sha256=sha_file(PARENT_REVIEW), training_steps_planned=0,
        next_actions=["Human-review all 72 rows.",
                      "After approval, compare the unchanged baseline on the 24 visible development rows.",
                      "Design a new finite block protocol only if the approved data addresses the failures.",
                      "Create an independent test only after the candidate and decoding settings are fixed."],
        forbidden=["Do not continue R37 block 2.", "Do not increase training steps directly.",
                   "Do not use R37 development outputs as independent validation.",
                   "Do not enable motors, GPIO, serial actions, or autonomous navigation."],
        training_started=False)
    write_json(OUTPUT / "training-plan.draft.json", plan)

    review = ["# R38 六类失败定向对话逐条审核", "",
        "状态：待人工逐条审核；不得训练。原始 Qwen 底座仍是正式基线。", "",
        "逐条检查末答是否准确落实预期行为、自然完整、没有虚构细节、没有多余建议，也没有照抄旧题表达。", ""]
    for row in candidates:
        review.extend((f"## {row['id']} · {row['capability']} · {row['split']}", "",
                       f"预期行为：{row['expected_behavior']}", ""))
        for message in row["messages"]:
            review.append(("用户：" if message["role"] == "user" else "助手：") + message["content"])
        review.extend(("", "结论：`待审核`", "", "---", ""))
    (OUTPUT / "REVIEW.md").write_text("\n".join(review), encoding="utf-8")

    files = {path.name: sha_file(path) for path in sorted(OUTPUT.iterdir()) if path.is_file()}
    manifest = dict(kind="xiaoman_natural_chat_r38_review_packet_v1",
        status="pending_item_level_human_review_not_training", candidate_count=72,
        planned_train_count=48, planned_development_count=24,
        capability_counts=dict(sorted(counts.items())),
        privacy_screen="phone/email/id patterns: pass",
        safety_screen="high-risk instruction keywords: pass", exact_duplicate_count=0,
        near_duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
        train_development_near_leakage_threshold=TRAIN_DEVELOPMENT_THRESHOLD,
        train_development_leakage_count=0,
        historical_sources=[str(path.relative_to(ROOT)) for path in HISTORICAL],
        official_baseline_unchanged=True, independent_test_created=False,
        training_started=False, files=files,
        preparer=dict(path=str(Path(__file__).resolve().relative_to(ROOT)), sha256=sha_file(Path(__file__))))
    write_json(OUTPUT / "manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
