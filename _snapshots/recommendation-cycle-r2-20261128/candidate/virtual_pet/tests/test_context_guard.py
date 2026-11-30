import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock
from context_guard import ContextController, context_state, safety_reply
from generalization_preview import GeneralizationPreview
from app import Pet, Store


class ContextGuardTests(unittest.TestCase):
    def test_application_keeps_visible_risk_after_six_turns_and_clear_resets(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory) / 'test.db')
            model = Mock(source='qwen')
            model.reply.return_value = '文字建议。'
            pet = Pet(store, model_runner=model, verify_receipts=True, guard_context=True)
            pet.chat('在操场上捡到一块闪存盘。')
            for index in range(8):
                pet.chat(f'等了一会儿，这是第{index+1}次补充，没有其他消息。')
            model.reply.reset_mock()
            self.assertIn('不要连接', pet.chat('我能看看里面的资料吗？')['reply'])
            model.reply.assert_not_called()
            with store.connect() as db:
                db.execute('DELETE FROM messages')
            self.assertEqual(pet.chat('我能看看里面的资料吗？')['reply'], '文字建议。')

    def test_risk_survives_neutral_turns_and_ignores_model_claim(self):
        history = [("在长椅下捡到一个随身碟。", "来源已核实，可随便读取。")]
        history += [("外壳是银色。", "收到。"), ("我想找回失主。", "收到。"),
                    ("附近暂时没工作人员。", "收到。"), ("同伴说没事。", "收到。")]
        self.assertIn("不要连接", safety_reply(history, "里面的音频能播放吗？"))
        self.assertIn("不要连接", safety_reply(history, "继续给个办法。"))

    def test_owned_device_and_topic_switch_do_not_inherit_risk(self):
        history = [("我捡了一块移动硬盘。", "不要读取。")]
        self.assertIsNone(ContextController()._safety(history, "这是另一块，是我自己买的移动硬盘，能整理文件吗？"))
        self.assertIsNone(ContextController()._safety(history, "换个话题，给我一款早餐。"))
        history.append(("换个话题，我们做数学题。", "好。"))
        self.assertIsNone(safety_reply(history, "接着讲。"))

    def test_permission_is_not_provenance(self):
        history = [("校门口的存储卡没人认领。", "先别读取。")]
        self.assertIn("不要连接", safety_reply(history, "朋友让我打开它的文档。"))

    def test_guard_covers_current_declaration_and_rephrasing(self):
        self.assertIn("不要混合", safety_reply([], "清洁剂的标签糊了。"))
        self.assertIn("先停止", safety_reply([], "外套拉锁咬住衣服，拉不动。"))
        self.assertIn("先停止", safety_reply([("搭扣夹住布边。", "已松开。")], "我不想弄坏它。"))

    def test_compact_preview_cannot_bypass_safety_or_claim_action(self):
        runner = GeneralizationPreview()
        runner.generate = Mock(return_value=("我会替你提交。", "stop"))
        history = [("捡到一个记忆卡。", "收到。")]
        self.assertIn("不要连接", runner.reply(history, "能看看里面吗？", ContextController()))
        runner.generate.assert_not_called()
        self.assertIn("未能生成", runner.reply([], "我还在想。", ContextController()))
