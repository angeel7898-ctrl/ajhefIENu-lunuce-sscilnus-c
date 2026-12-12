"""Offline burst, recovery and backpressure tests using the real SQLite queue."""
import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ['BOT_TOKEN'] = '123456:test-offline'
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
import bot
from aiogram.methods import SendPhoto


class BatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.store = bot.JobQueue(Path(folder) / 'queue.db')
        self.addCleanup(self.store.close)
        self.api = AsyncMock()
        self.enterContext(patch.multiple(
            bot, _QUEUE_TASK=None, _QUEUE_WAKE=asyncio.Event(), _JOB_QUEUE=self.store,
            _QUEUE_NOTICES={}, _QUEUE_STOPPING=False, _QUEUE_CURRENT=None,
            _CHAT_SEND_AT={}, _RECOVERY_DELAY=.01, ALLOWED_USER_ID=0))
        self.addAsyncCleanup(self.stop)

    async def stop(self):
        if bot._QUEUE_TASK:
            bot._QUEUE_TASK.cancel()
            await asyncio.gather(bot._QUEUE_TASK, return_exceptions=True)

    async def wait_until(self, check, deadline=5):
        async def wait():
            while not check():
                await asyncio.sleep(.005)
        await asyncio.wait_for(wait(), deadline)

    def fill(self, n):
        for i in range(n):
            self.store.enqueue(str(i), 7, i, str(i), 'Moon House')

    async def test_100_forwarded_posts_share_ack_and_keep_order(self):
        seen = []
        async def prepare(api, chat, draft):
            seen.append(draft.source_caption)
            return True
        self.enterContext(patch.object(bot, '_prepare_with_ai', prepare))
        captions = [f'Moon House {i}' for i in range(100)]
        messages = [SimpleNamespace(chat=SimpleNamespace(id=7), message_id=i, text=caption, photo=None)
                    for i, caption in enumerate(captions)]
        await asyncio.gather(*(bot.forwarded_sample_hint(msg, self.api) for msg in messages))
        await self.wait_until(lambda: self.store.stats(7)[0].get('done') == 100)
        self.assertEqual(seen, captions)
        self.api.send_message.assert_awaited_once()

    async def test_cancelled_job_and_timeout_do_not_stop_next_post(self):
        self.fill(10)
        async def prepare(api, chat, draft):
            if draft.photo_ids == ['1']:
                raise asyncio.CancelledError
            if draft.photo_ids == ['4']:
                await asyncio.Event().wait()
            return True
        self.enterContext(patch.object(bot, 'QUEUE_JOB_TIMEOUT', .08))
        self.enterContext(patch.object(bot, '_prepare_with_ai', prepare))
        bot._ensure_queue_worker(self.api)
        await self.wait_until(lambda: self.store.stats(7)[0].get('done') == 8)
        self.assertEqual(self.store.stats(7), ({'done': 8, 'failed': 2}, None))
        self.assertFalse(bot._QUEUE_TASK.done())

    async def test_unexpected_consumer_failure_restarts_without_new_input(self):
        self.fill(3)
        original = self.store.claim
        def interrupted():
            original()
            self.store.claim = original
            raise RuntimeError('interrupted after claiming')
        self.store.claim = interrupted
        self.enterContext(patch.object(bot, '_prepare_with_ai', AsyncMock(return_value=True)))
        bot._ensure_queue_worker(self.api)
        await self.wait_until(lambda: self.store.stats(7)[0].get('done') == 3)

    async def test_bad_json_does_not_block_next_job(self):
        self.fill(2)
        with self.store.db:
            self.store.db.execute("UPDATE jobs SET payload='{' WHERE id=1")
        self.assertEqual(self.store.claim()['id'], 2)
        self.assertEqual(self.store.stats(7)[0]['failed'], 1)

    async def test_skip_does_not_cancel_consumer(self):
        self.fill(2)
        started = asyncio.Event()
        async def prepare(api, chat, draft):
            if draft.photo_ids == ['0']:
                started.set()
                await asyncio.Event().wait()
            return True
        self.enterContext(patch.object(bot, '_prepare_with_ai', prepare))
        bot._ensure_queue_worker(self.api)
        await asyncio.wait_for(started.wait(), 2)
        await bot.queue_skip_command(SimpleNamespace(chat=SimpleNamespace(id=7), answer=AsyncMock()))
        await self.wait_until(lambda: self.store.stats(7)[0].get('done') == 1)
        self.assertEqual(self.store.stats(7)[0]['failed'], 1)
        self.assertFalse(bot._QUEUE_TASK.done())

    async def test_shutdown_releases_inflight_job(self):
        self.fill(2)
        started = asyncio.Event()
        async def wait(*args):
            started.set()
            await asyncio.Event().wait()
        self.enterContext(patch.object(bot, '_prepare_with_ai', wait))
        bot._ensure_queue_worker(self.api)
        await asyncio.wait_for(started.wait(), 2)
        await self.stop()
        self.assertEqual(self.store.stats(7), ({'pending': 2}, None))

    async def test_cooldown_from_status_does_not_consume_delivery_budget(self):
        bot._CHAT_SEND_AT[7] = time.monotonic() + 120
        request = AsyncMock()
        token = bot._QUEUE_ACTIVE.set((self.store, 1))
        try:
            with self.assertRaises(bot.TelegramRetryAfter) as caught:
                await asyncio.wait_for(bot._telegram_flood_retry(
                    request, self.api, SendPhoto(chat_id=7, photo='cover')), .5)
            self.assertGreaterEqual(caught.exception.retry_after, 119)
            request.assert_not_awaited()
        finally:
            bot._QUEUE_ACTIVE.reset(token)

    async def test_rate_limit_resumes_after_restart_with_no_duplicate_templates(self):
        self.fill(1)
        self.store.claim()
        self.store.checkpoint(1, {'photo_ids':['cover'], 'data':{'name':'Moon House', 'version':'1.0'},
                                  'source_caption':''})
        self.store.release(1)
        self.enterContext(patch.object(bot, 'prepare_language_emoji', AsyncMock()))
        self.enterContext(patch.object(bot, '_CHAT_SEND_GAP', .001))
        self.enterContext(patch.object(bot, 'DELIVERY_STAGE_TIMEOUT', .8))
        sent = []
        limited = False
        async def request(api, method):
            nonlocal limited
            if len(sent) == 2 and not limited:
                limited = True
                raise bot.TelegramRetryAfter(method, 'pause', 1)
            sent.append(method.caption)
        async def send(**kw):
            return await bot._telegram_flood_retry(request, self.api, SendPhoto(**kw))
        self.api.send_photo.side_effect = send
        bot._ensure_queue_worker(self.api)
        await self.wait_until(lambda: (self.store.next_job() or {'error':''})['error'] == 'retry_after')
        self.assertEqual(self.store.sent_slots(1), {1, 2})
        pause_until = self.store.next_job()['ready_at']
        await self.stop()
        self.store.recover()
        bot._CHAT_SEND_AT.clear()
        bot._ensure_queue_worker(self.api)
        await self.wait_until(lambda: self.store.stats(7)[0].get('done') == 1)
        self.assertGreaterEqual(time.time(), pause_until)
        self.assertEqual(len(sent), 5)
        self.assertEqual(len(set(sent)), 5)
        self.assertEqual(self.store.sent_slots(1), {1,2,3,4,5})
