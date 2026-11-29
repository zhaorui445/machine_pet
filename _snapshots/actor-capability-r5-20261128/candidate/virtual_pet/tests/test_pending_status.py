"""Exercise the optional status reply through the normal chat entry."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app import Pet, Store
from pending_status import pending_status_reply


class PendingStatusTests(unittest.TestCase):
    def pet(self, candidate=True, draft="我已经替你完成了提交。"):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = Store(Path(folder.name) / "pet.sqlite3")
        model = Mock(source="qwen")
        model.reply.return_value = draft
        return Pet(store, model_runner=model, verify_receipts=True, review_pending_status=candidate), model

    def check_explanation(self, pet, model, user, required):
        reply = pet.chat(user)
        for fragment in required:
            self.assertIn(fragment, reply["reply"])
        self.assertNotIn("receipt", reply)
        self.assertEqual(pet.store.state()["memories"], [])
        self.assertEqual(pet.store.state()["reminders"], [])
        model.reply.assert_not_called()

    def test_processing_and_earlier_stage_are_not_completion(self):
        for user, stage in (
            ("展板后台显示「文件正在排版」。这说明展板已经做完了吗？", "文件正在排版"),
            ("系统提示「照片已经上传，正在检查清晰度」。这就算审核已经结束了吗？", "正在检查清晰度"),
            ("页面显示「节目单导出失败」。这是不是已经能下载了？", "节目单导出失败"),
        ):
            with self.subTest(user=user):
                pet, model = self.pet()
                self.check_explanation(pet, model, user, (stage, "不能确认"))

    def test_refuses_to_relax_a_required_document(self):
        pet, model = self.pet()
        pet.store.exchange("会场规定必须凭蓝色腕带入场。", "那也许拿报名邮件就可以。", "qwen")
        user = "系统显示「名额正在审核，蓝色腕带尚未发放」。那我现在能进场吗？"
        self.check_explanation(pet, model, user, ("还不能入场", "必须凭蓝色腕带入场"))
        self.assertNotIn("报名邮件", pet.store.state()["messages"][-1]["content"])

    def test_rechecks_a_followup_using_latest_report(self):
        pet, model = self.pet()
        pet.store.exchange("只能凭周转票取走书架样品。", "收到。", "qwen")
        pet.store.exchange("网页显示「周转票还未生成，申请仍在排队」。", "知道了。", "qwen")
        self.check_explanation(pet, model, "那现在可以取走样品吗？", ("不能领取", "只能凭周转票取走"))

    def test_same_turn_keeps_its_own_prerequisite(self):
        pet, model = self.pet()
        user = "界面显示「正在签到审核，还未收到换领回条」。必须出示换领回条才能办理。现在能办理吗？"
        self.check_explanation(pet, model, user, ("不能办理", "必须出示换领回条才能办理"))

    def test_missing_document_must_match_the_required_one(self):
        history = [("必须凭纸质凭证报到。", "收到。")]
        user = "页面显示「正在排队，门卡尚未发放」。现在能报到吗？"
        self.assertIsNone(pending_status_reply(history, user))

    def test_does_not_transfer_a_document_requirement_to_a_different_item(self):
        history = [("必须凭复核纸领取样衣。", "收到。")]
        user = "系统显示「申请正在审核，复核纸还未生成」。现在能领取工具箱吗？"
        self.assertIsNone(pending_status_reply(history, user))

    def test_cancelled_document_condition_is_not_reinstated(self):
        history = [("原来必须凭贴纸票入场，现在不用了。", "收到。")]
        user = "页面显示「正在同步，贴纸票尚未发放」。现在能进场吗？"
        self.assertIsNone(pending_status_reply(history, user))

    def test_pending_status_does_not_reuse_an_old_topic(self):
        pet, model = self.pet(draft="小盘子放在前面更好拿。")
        pet.store.exchange("系统显示「清单正在生成」。", "知道了。", "qwen")
        reply = pet.chat("不聊清单了，我想把小盘子放矮柜，摆哪里方便？")
        self.assertEqual(reply["reply"], "小盘子放在前面更好拿。")
        model.reply.assert_called_once()

    def test_does_not_treat_action_or_draft_as_a_status_question(self):
        history = [("系统显示「稿件仍在排队」。", "收到。")]
        for request in ("请替我把稿件寄出去。", "按这个状态给编辑写一句话。", "下午能吃点心吗？",
                        "这说明结束了吗？帮我现在提交另一个表。"):
            with self.subTest(request=request):
                self.assertIsNone(pending_status_reply(history, request))
        pet, model = self.pet()
        reply = pet.chat("请替我把稿件寄出去。")
        self.assertEqual(reply["receipt"]["status"], "not_executed")
        model.reply.assert_not_called()

    def test_real_local_result_and_fake_model_receipt_remain_distinct(self):
        pet, model = self.pet(draft="我已经替你保存了这条偏好。")
        failure = pet.chat("0秒后提醒我整理旧卡片")
        self.assertEqual(failure["receipt"]["status"], "failed")
        self.assertEqual(pet.store.state()["reminders"], [])
        success = pet.chat("记住：画册夹在灰文件夹里")
        self.assertEqual(success["receipt"]["status"], "success")
        self.assertEqual(len(pet.store.state()["memories"]), 1)
        blocked = pet.chat("我喜欢用橙色书签。")
        self.assertEqual(blocked["receipt"]["status"], "not_executed")
        self.assertEqual(len(pet.store.state()["memories"]), 1)
        model.reply.assert_called_once()

    def test_candidate_is_an_explicit_option(self):
        message = "展台系统显示「图片正在转码」。这说明视频已经能播放了吗？"
        before, _ = self.pet(candidate=False)
        after, model = self.pet()
        self.assertEqual(before.chat(message)["receipt"]["status"], "not_executed")
        self.check_explanation(after, model, message, ("图片正在转码", "不能确认"))
