import requests
from .models import Child, Comment
from .utils import classify_comment
from .email_service import send_toxic_comment_alert_if_needed

def fetch_comments_for_child(child: Child):
    """
    Fetches Instagram comments for a single child using stored insta_id and token.
    Avoids duplicates in DB and classifies comments before saving.
    """
    if not child.instagram_user_id or not child.access_token:
        return {"error": "Missing Instagram ID or access token"}

    url = f"https://graph.facebook.com/v23.0/{child.instagram_user_id}/media"
    params = {
        "fields": "id,caption,comments{id,text,username,timestamp}",
        "access_token": child.access_token
    }
    
    try:
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code != 200:
            return {"error": f"API Error {resp.status_code}: {resp.text}"}

        data = resp.json()

        if "data" not in data:
            return {"error": "No media found"}

        new_comments_count = 0
        total_comments_processed = 0

        for media in data["data"]:
            if "comments" in media:
                for comment in media["comments"]["data"]:
                    total_comments_processed += 1
                    # Check if comment exists for this specific child only
                    if not Comment.objects.filter(comment_id=comment["id"], child=child).exists():
                        # New comment for this child, classify sentiment
                        sentiment = classify_comment(comment["text"])
                        
                        # Create the comment
                        new_comment = Comment.objects.create(
                            child=child,
                            comment_id=comment["id"],
                            post_id=media["id"],
                            text=comment["text"],
                            username=comment["username"],
                            sentiment=sentiment
                        )
                        new_comments_count += 1
                        
                        # Send email alert if toxic comment detected
                        if sentiment == "toxic":
                            send_toxic_comment_alert_if_needed(new_comment)

        pending_alerts_sent = 0
        pending_toxic_comments = Comment.objects.filter(
            child=child,
            sentiment="toxic",
            email_alert_sent=False,
        ).select_related("child", "child__parent")
        for toxic_comment in pending_toxic_comments:
            if send_toxic_comment_alert_if_needed(toxic_comment):
                pending_alerts_sent += 1

        return {
            "success": True, 
            "new_comments": new_comments_count,
            "alerts_sent": pending_alerts_sent,
            "total_comments_processed": total_comments_processed,
            "message": f"Processed {total_comments_processed} comments, added {new_comments_count} new ones"
        }
        
    except requests.exceptions.Timeout:
        return {"error": "Request timeout - Instagram API might be slow"}
    except requests.exceptions.RequestException as e:
        return {"error": f"Request failed: {str(e)}"}
    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}
