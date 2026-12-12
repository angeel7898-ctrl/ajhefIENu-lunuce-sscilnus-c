"""Offline checks for queue recovery, delivery and Telegram message limits."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ['BOT_TOKEN'] = '123456:test-offline'
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
import bot
from job_queue import JobQueue


class QueueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(folder) / 'jobs.sqlite3'
        self.queue = JobQueue(self.path)
        self.addCleanup(lambda: self.queue.close())

    def test_album_keeps_position_order_and_unique_photos(self):
        q = self.queue
        first, created = q.enqueue('album', 7, 12, 'b')
        self.assertTrue(created)
        second, _ = q.enqueue('photo', 7, 13, 'c')
        self.assertEqual(q.enqueue('album', 7, 11, 'a'), (first, False))
        self.assertEqual(q.enqueue('album', 7, 12, 'b'), (first, False))
        album = q.claim()
        self.assertEqual(album['id'], first)
        self.assertEqual([x['photo_id'] for x in album['payload']['items']], ['a', 'b'])
        q.finish(first)
        self.assertEqual(q.claim()['id'], second)

    async def test_restart_and_retry_skip_delivered_posts(self):
        job, _ = self.queue.enqueue('photo', 7, 1, 'cover')
        self.queue.claim()
        self.queue.mark_sent(job, 1)
        self.queue.mark_sent(job, 3)
        self.queue.close()
        self.queue = JobQueue(self.path)
        self.queue.recover()
        self.assertEqual(self.queue.claim()['id'], job)
        self.queue.finish(job, 'interrupted')
        self.assertEqual(self.queue.retry_failed(8), 0)
        self.assertEqual(self.queue.retry_failed(7), 1)
        self.assertEqual(self.queue.claim()['id'], job)
        fake = AsyncMock()
        token = bot._QUEUE_ACTIVE.set((self.queue, job))
        try:
            draft = bot.Draft(['cover'], {'name': 'Test', 'version': '3.7'}, '')
            with patch.object(bot, 'prepare_language_emoji', AsyncMock()) as flags:
                self.assertTrue(await bot.render_draft(fake, 7, draft))
                self.assertTrue(await bot.render_draft(fake, 7, draft))
                flags.assert_not_awaited()
            self.assertEqual([x.kwargs['caption'] for x in fake.send_photo.await_args_list],
                             [bot.render_post(draft.data, slot=i) for i in (2, 4, 5)])
            self.assertEqual(self.queue.sent_slots(job), {1, 2, 3, 4, 5})
        finally:
            bot._QUEUE_ACTIVE.reset(token)

    async def test_text_only_post_preserves_long_manual_description(self):
        fake = AsyncMock()
        description = 'Длинная строка 🌿 ' * 90
        data = {'name': 'Test', 'description': description, '_provided': ['description']}
        with patch.object(bot, 'saved_post_slots', return_value=[5]):
            self.assertTrue(await bot.render_draft(fake, 7, bot.Draft([], data, '')))
        fake.send_message.assert_awaited_once()
        self.assertIn(description.strip(), fake.send_message.await_args.args[1])

    def test_generated_emoji_text_fills_caption_without_cutting_surrogate_pair(self):
        data = {'name': 'Test', 'description': '🌿' * 1000}
        posts = bot._fit_generated_description(data, [5])
        self.assertTrue(data['description'].endswith('…'))
        self.assertGreater(bot.caption_length_plain(posts[0][1]), 1000)
        self.assertLessEqual(bot.caption_length_plain(posts[0][1]), 1024)
