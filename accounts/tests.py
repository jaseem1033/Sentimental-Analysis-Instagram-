from django.contrib.auth.models import User
from django.core import mail
from django.test import TestCase, override_settings
from unittest.mock import patch
from rest_framework.test import APIClient

from accounts import services
from accounts.email_service import send_toxic_comment_alert_if_needed
from accounts.models import Child, Comment


@override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend")
class ToxicCommentAlertTests(TestCase):
    def setUp(self):
        self.parent = User.objects.create_user(
            username="parent1",
            password="testpass123",
            email="parent@example.com",
        )
        self.other_parent = User.objects.create_user(
            username="parent2",
            password="testpass123",
            email="other@example.com",
        )
        self.child = Child.objects.create(
            parent=self.parent,
            username="child1",
            instagram_user_id="insta-child-1",
            access_token="token-1",
        )
        self.other_child = Child.objects.create(
            parent=self.other_parent,
            username="child2",
            instagram_user_id="insta-child-2",
            access_token="token-2",
        )
        self.client = APIClient()
        self.client.force_authenticate(user=self.parent)

    def test_send_toxic_comment_alert_only_once_per_comment(self):
        comment = Comment.objects.create(
            child=self.child,
            post_id="post-1",
            comment_id="comment-1",
            username="commenter",
            text="This is toxic",
            sentiment="toxic",
        )

        first_result = send_toxic_comment_alert_if_needed(comment)
        comment.refresh_from_db()
        second_result = send_toxic_comment_alert_if_needed(comment)

        self.assertTrue(first_result)
        self.assertFalse(second_result)
        self.assertTrue(comment.email_alert_sent)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["parent@example.com"])

    def test_toxic_comments_endpoint_sends_pending_alerts_for_authenticated_parent(self):
        pending_comment = Comment.objects.create(
            child=self.child,
            post_id="post-2",
            comment_id="comment-2",
            username="commenter",
            text="This is toxic",
            sentiment="toxic",
            email_alert_sent=False,
        )
        Comment.objects.create(
            child=self.other_child,
            post_id="post-3",
            comment_id="comment-3",
            username="other-commenter",
            text="This is toxic too",
            sentiment="toxic",
            email_alert_sent=False,
        )

        response = self.client.get("/api/accounts/toxic-comments/")
        pending_comment.refresh_from_db()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data), 1)
        self.assertEqual(response.data[0]["comment_id"], "comment-2")
        self.assertTrue(pending_comment.email_alert_sent)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["parent@example.com"])

    @patch("accounts.services.requests.get")
    def test_fetch_comments_for_child_backfills_pending_toxic_alerts(self, mock_get):
        Comment.objects.create(
            child=self.child,
            post_id="post-existing",
            comment_id="comment-existing",
            username="commenter",
            text="Existing toxic comment",
            sentiment="toxic",
            email_alert_sent=False,
        )

        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"data": []}

        result = services.fetch_comments_for_child(self.child)

        self.assertTrue(result["success"])
        self.assertEqual(result["alerts_sent"], 1)
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, ["parent@example.com"])
