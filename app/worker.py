from functools import lru_cache

from celery import Celery

from app.config import get_settings
from app.container import build_container
from app.domain.errors import Busy

settings = get_settings()
celery_app = Celery("docsearch", broker=settings.redis_url)
celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    task_time_limit=600,
    broker_transport_options={"visibility_timeout": 3600},
    task_publish_retry_policy={"max_retries": 2},
)


@lru_cache
def container():
    return build_container(get_settings())  # built lazily, once per worker process


# name="documents.process" A fixed task name, so moving the function doesn't change it
# autoretry_for=(Exception,) Retry automatically when an error escapes the function
# retry_backoff=10 Delays grow exponentially: 10, 20, 40, 80, 160 seconds
# retry_jitter=True Picks a random delay up to that value, so failed tasks don't all retry at once
# max_retries=5 Up to 6 attempts in total
# bind=True Passes the task itself as self, needed for self.retry
@celery_app.task(
    name="documents.process",
    autoretry_for=(Exception,),
    retry_backoff=10,
    retry_jitter=True,
    max_retries=5,
    bind=True,
)
def process_document(self, tenant_id: str, document_id: str) -> None:
    try:
        container().ingestion.process(tenant_id, document_id)
    except Busy as exc:
        # If the holder crashed, its claim is stale by the time we come back.
        raise self.retry(exc=exc, countdown=settings.stale_processing_seconds + 30)


class CeleryQueue:
    def enqueue(self, tenant_id: str, document_id: str) -> None:
        process_document.delay(tenant_id, document_id)
