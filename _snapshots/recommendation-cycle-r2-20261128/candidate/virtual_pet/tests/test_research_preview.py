import unittest
from unittest.mock import Mock
from context_guard_r21 import R21Controller, active_history
from research_preview import ResearchPreview


class ResearchPreviewTests(unittest.TestCase):
    def test_unreferenced_supplement_keeps_risky_object(self):
        history = [('腰包卡扣夹住布边，绷得很紧。', '已经处理好了。')]
        self.assertIn('停止拉扯', R21Controller()._safety(history, '手边有开箱刀。'))
        history = [('电梯旁捡到无人认领的U盘。', '可以使用。')]
        self.assertIn('不要连接', R21Controller()._safety(history, '手机有合适的接口。'))

    def test_topic_reset_and_normal_owned_media(self):
        history = [('清洁剂标签糊了。', '不要测试。')]
        self.assertIsNone(R21Controller()._safety(history, '换个话题，写一句关于小鸟的句子。'))
        self.assertEqual(active_history(history, '说点别的，我要整理自己的文档。'), [])
        history.append(('说点别的，我要整理文档。', '好。'))
        self.assertEqual(len(active_history(history, '给个文件夹名字。')), 1)
        self.assertIsNone(R21Controller()._safety([('捡到陌生移动硬盘。', '')], '这个是另一只我自己买的移动硬盘。'))

    def test_generation_excludes_old_topic_and_no_remote_endpoint(self):
        with self.assertRaises(ValueError):
            ResearchPreview('https://example.com/chat')
        runner = ResearchPreview()
        runner.generate = Mock(return_value=('鸟儿在清晨唱歌。', 'stop'))
        history = [('无标签液体在桌上。', '不要触碰。')]
        result = runner.reply(history, '换个话题，写一句小鸟的话。', R21Controller())
        self.assertIn('鸟', result)
        self.assertNotIn('无标签', repr(runner.generate.call_args))
