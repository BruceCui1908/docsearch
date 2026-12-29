from functools import lru_cache

from celery import Celery

from .config import get_settings
from .container import build_container
from .domain.errors import Busy

settings = get_settings()
celery_app = Celery("docsearch", broker=settings.redis_url)
celery_app.conf.update(
    task_acks_late=True, task_reject_on_worker_lost=True, worker_prefetch_multiplier=1,
    task_ignore_result=True, task_time_limit=600,
    broker_transport_options={"visibility_timeout": 3600},
    task_publish_retry_policy={"max_retries": 2})


@lru_cache
def container():
    return build_container(get_settings())  # built lazily, once per worker process


@celery_app.task(name="documents.process", autoretry_for=(Exception,),
                 retry_backoff=10, retry_jitter=True, max_retries=5, bind=True)
def process_document(self, tenant_id: str, document_id: str) -> None:
    try:
        container().ingestion.process(tenant_id, document_id)
    except Busy as exc:
        # If the holder crashed, its claim is stale by the time we come back.
        raise self.retry(exc=exc, countdown=settings.stale_processing_seconds + 30)


class CeleryQueue:
    def enqueue(self, tenant_id: str, document_id: str) -> None:
        process_document.delay(tenant_id, document_id)
