"""Langfuse 추적(선택 기능, 이슈 #61).

스위치(`LANGFUSE_ENABLED`)가 꺼져 있으면 아무것도 하지 않고 langfuse 라이브러리도 가져오지 않는다.
langfuse는 개발용 의존성이라 서버 이미지에는 없다(로컬·평가 전용). 패키지가 없는 곳에서 스위치를 켜면 경고만
남기고 추적 없이 서비스한다.

보내는 것: 단계 이름, 프롬프트 버전, 모델 이름, 시도 횟수, 지연, 토큰 수, 오류 코드, 요청 ID, 요청 종류, HTTP 상태.
기본으로는 보내지 않는 것: 사용자 문장, 모델 출력. 두 번째 스위치(`LANGFUSE_CAPTURE_TEXT`)를 켰을 때만
`Record.question`(사용자 질문)과 `Record.answer`(모델 출력 원문)가 보낸다. 로컬·평가에서 프롬프트를 볼 때 쓰는 값이다.
모델 출력은 검증·가공 전 원문이다. 모델이 뽑은 조건(filters)이 들어 있고, 모델이 입력(이전 대화 조건 포함)을
되풀이하면 그 내용도 그대로 실린다. 그래서 이 스위치는 실제 사용자 문장이 있는 환경에서 켜지 않는다.
호출 기록은 같은 버전의 Langfuse 프롬프트와 연결한다(이름과 Langfuse 버전 번호만 싣는다). 연결할 프롬프트는 시작할 때
뒤에서 한 번 읽어 두고(`_load_prompts`), 요청을 처리하는 동안에는 Langfuse를 조회하지 않는다. 읽지 못했거나 저장소의
본문과 다르면 연결하지 않고 버전 이름만 남긴다.
이 모듈이 직접 싣지 않는 것: 프롬프트 본문(시스템 지시문), 코드가 조립한 모델 입력 블록, 코드가 만든 최종 검색
명세. 이 모듈의 함수는 그런 값을 인자로 받지 않는다.
문장은 글자로만 보낸다. Langfuse SDK는 기록의 값(문자열 안의 JSON 포함)에서 data URI나 미디어 모양의 값을 찾으면
풀어서 파일로 따로 올린다. 그래서 문장 스위치가 켜져 있으면 클라이언트를 만드는 동안만 SDK의 파일 올리기 기능을
끄고(`LANGFUSE_MEDIA_UPLOAD_ENABLED=false`, SDK가 만들 때 한 번 읽는 환경 변수. 만든 뒤 원래 값으로 되돌린다),
꺼진 것이 확인될 때만 문장을 보낸다.
이것은 보내는 쪽만 막는다. Langfuse 서버는 받은 값이 data URI면 자체적으로 파일로 저장해 참조로 바꾼다(막지 않는다).

Langfuse로 나가는 통로는 이 모듈 전용이다. 프로세스 공용 OpenTelemetry 통로에 붙이지 않고, Langfuse SDK가
직접 만든 관측만 내보낸다. 같은 프로세스에 다른 LLM 계측이 들어와도 그쪽이 모은 내용은 여기로 나가지 않는다.

관측을 만들고 갱신하는 일은 요청을 처리하는 흐름 안에서 일어난다(메모리 작업). Langfuse로 보내는 일은 SDK가
뒤에서 모아서 하고, 요청 처리 중에는 전송을 기다리지 않는다. 이 모듈 안에서 난 오류는 로그만 남기고 삼킨다.
서버를 끌 때는 남은 기록을 SHUTDOWN_SECONDS 동안만 보내고, 그 안에 못 보낸 기록은 버린다(프로세스 종료를
붙잡지 않는다).
"""

import asyncio
import json
import logging
import os
import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from fastapi import FastAPI

from app.config import Settings
from app.errors import SearchError

logger = logging.getLogger(__name__)
SHUTDOWN_SECONDS = 5.0  # 종료할 때 남은 기록을 보내려고 기다리는 최대 시간. 넘으면 버린다
EXPORT_TIMEOUT_SECONDS = 5  # Langfuse로 보내는 요청 하나의 제한 시간(뒤에서 도는 전송 스레드에만 걸린다)
PROMPTS_WAIT_SECONDS = 5.0  # 시작할 때 프롬프트 연결 준비를 기다리는 최대 시간. 넘으면 준비되는 대로 연결한다
SDK_SCOPE = "langfuse-sdk"  # Langfuse SDK가 만든 관측의 계측 이름. 이 이름의 관측만 내보낸다
SERVICE_NAME = "ureka-recommend"  # Langfuse 기록에 찍히는 서비스 이름
MEDIA_SWITCH = "LANGFUSE_MEDIA_UPLOAD_ENABLED"  # SDK가 직접 읽는다. 기록 값의 data URI를 파일로 올리는 기능
_MEDIA_SWITCH_LOCK = threading.Lock()  # 환경 변수를 잠깐 바꾸는 구간을 한 번에 하나만 지나가게 한다


def own_observation(span: object) -> bool:
    """Langfuse SDK가 직접 만든 관측인가. 다른 계측이 만든 것은 내보내지 않는다."""
    scope = getattr(span, "instrumentation_scope", None)
    return scope is not None and scope.name == SDK_SCOPE


def start(app: FastAPI, settings: Settings) -> None:
    """스위치가 켜져 있고 키가 있으면 Langfuse 클라이언트를 만든다. 실패하면 추적 없이 서비스한다."""
    app.state.langfuse = None
    app.state.langfuse_capture_text = False
    app.state.langfuse_prompts = {}
    app.state.langfuse_prompts_loader = None
    if not settings.langfuse_enabled:
        return
    public, secret = settings.langfuse_public_key.get_secret_value(), settings.langfuse_secret_key.get_secret_value()
    if not public or not secret:
        logger.warning("LANGFUSE_ENABLED is true but the Langfuse keys are empty; tracing stays off")
        return
    try:
        from langfuse import Langfuse  # 꺼져 있을 때는 가져오지 않는다(시작 시간·메모리)
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError:
        # 서버 이미지에는 langfuse가 없다(개발용 의존성). 켜려면 requirements-dev.txt로 설치한 환경이어야 한다
        logger.warning("LANGFUSE_ENABLED is true but the langfuse package is not installed; tracing stays off")
        return
    except Exception:  # 가져오는 중에 난 다른 오류도 서비스 시작을 막지 않는다
        logger.warning("Langfuse client could not start; tracing stays off", exc_info=True)
        return
    # 문장을 보낼 때만 SDK의 파일 올리기를 끈다. SDK는 이 값을 클라이언트를 만들 때 한 번 읽으므로, 만드는 동안만
    # 바꾸고 원래 값으로 되돌린다. 읽기부터 되돌리기까지 잠가서, 이 함수가 동시에 두 번 돌아도 서로의 임시 값을
    # 원래 값으로 착각하지 않게 한다. 한계: 이 모듈 밖의 코드가 그 사이에 Langfuse 클라이언트를 만들면 임시 값을
    # 읽을 수 있다(이 서비스에는 그런 코드가 없다).
    with _MEDIA_SWITCH_LOCK:
        previous = os.environ.get(MEDIA_SWITCH)
        try:
            if settings.langfuse_capture_text:
                os.environ[MEDIA_SWITCH] = "false"
            app.state.langfuse = Langfuse(
                public_key=public,
                secret_key=secret,
                base_url=settings.langfuse_base_url,
                environment=settings.langfuse_environment or None,
                timeout=EXPORT_TIMEOUT_SECONDS,
                # 전용 통로: 프로세스 공용 통로에 등록하지 않는다. 종료는 stop()이 맡는다
                tracer_provider=TracerProvider(
                    resource=Resource.create({"service.name": SERVICE_NAME}), shutdown_on_exit=False
                ),
                should_export_span=own_observation,
                span_exporter=getattr(app.state, "langfuse_exporter", None),  # 시험에서만 넣는다
            )
            if settings.langfuse_capture_text:
                # 문장은 글자로만 나가야 한다. SDK의 파일 올리기가 꺼진 것이 확인될 때만 켠다
                app.state.langfuse_capture_text = _media_off(app.state.langfuse)
                if not app.state.langfuse_capture_text:
                    logger.warning(
                        "LANGFUSE_CAPTURE_TEXT is true but media upload is not confirmed off; text is not sent"
                    )
        except Exception:
            logger.warning("Langfuse client could not start; tracing stays off", exc_info=True)
        finally:
            if settings.langfuse_capture_text:
                if previous is None:
                    os.environ.pop(MEDIA_SWITCH, None)
                else:
                    os.environ[MEDIA_SWITCH] = previous
    if app.state.langfuse is not None:
        loader = threading.Thread(
            target=_load_prompts,
            args=(app.state.langfuse, app.state.langfuse_prompts),
            name="langfuse-prompts",
            daemon=True,  # 끝나지 않은 조회가 프로세스 종료를 붙잡지 않는다
        )
        app.state.langfuse_prompts_loader = loader
        loader.start()


def _load_prompts(client: object, linked: dict[str, object]) -> None:
    """등록된 프롬프트를 읽어 버전 이름 → Langfuse 프롬프트로 채운다. 실패하면 남은 것은 연결하지 않는다."""
    try:
        from langfuse.api import NotFoundError

        from app.prompt_sync import local_prompts

        missing = []
        for prompt in local_prompts():
            try:
                remote = client.get_prompt(  # type: ignore[attr-defined]
                    prompt.name,
                    label=prompt.version,
                    type="text",
                    cache_ttl_seconds=0,
                    max_retries=0,
                    fetch_timeout_seconds=EXPORT_TIMEOUT_SECONDS,
                )
            except NotFoundError:
                missing.append(prompt.version)
                continue
            if remote.prompt == prompt.text:
                linked[prompt.version] = remote
            else:  # 다른 본문에 연결하면 화면에서 쓰지 않은 프롬프트를 쓴 것으로 보인다
                missing.append(prompt.version)
        if missing:
            logger.warning(
                "Langfuse prompts not linked (missing or different): %s; run python -m app.prompt_sync",
                ", ".join(missing),
            )
    except Exception:
        logger.warning("Langfuse prompts could not be loaded; calls are recorded without the link", exc_info=True)


async def prompts_ready(app: FastAPI) -> None:
    """시작할 때 프롬프트 연결 준비를 PROMPTS_WAIT_SECONDS까지만 기다린다. 추적이 꺼져 있으면 바로 끝난다."""
    loader = getattr(app.state, "langfuse_prompts_loader", None)
    if loader is not None:
        await asyncio.to_thread(loader.join, PROMPTS_WAIT_SECONDS)


def _shutdown(client: object) -> None:
    try:
        client.shutdown()  # type: ignore[attr-defined]
    except Exception:
        logger.warning("Langfuse shutdown failed", exc_info=True)


async def stop(app: FastAPI) -> None:
    """남은 기록을 SHUTDOWN_SECONDS 동안만 보낸다. 넘으면 기다리지 않고, 못 보낸 기록은 버린다.

    전송은 데몬 스레드에서 한다. 제한 시간이 지나도 끝나지 않은 전송이 프로세스 종료를 붙잡지 않게 하기 위해서다.
    """
    client = getattr(app.state, "langfuse", None)
    app.state.langfuse = None
    app.state.langfuse_capture_text = False
    app.state.langfuse_prompts = {}
    app.state.langfuse_prompts_loader = None
    if client is None:
        return
    try:
        worker = threading.Thread(target=_shutdown, args=(client,), name="langfuse-shutdown", daemon=True)
        worker.start()
        await asyncio.to_thread(worker.join, SHUTDOWN_SECONDS)  # join은 제한 시간에 돌아오므로 이 대기는 남지 않는다
        if worker.is_alive():
            logger.warning("Langfuse shutdown did not finish in %.1fs; unsent records are dropped", SHUTDOWN_SECONDS)
    except Exception:
        logger.warning("Langfuse shutdown did not finish cleanly", exc_info=True)


def _sendable(text: str) -> str:
    """UTF-8로 보낼 수 없는 글자(짝 없는 surrogate)만 \\uXXXX 표기로 바꾼다.

    그대로 두면 전송 단계에서 값 전체가 빠진다.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace").decode("utf-8")
    return text


def _media_off(client: object) -> bool:
    """SDK의 파일 올리기가 꺼져 있는가. 확인할 수 없으면(SDK 내부가 바뀐 경우 포함) 꺼지지 않은 것으로 본다."""
    manager = getattr(getattr(client, "_resources", None), "_media_manager", None)
    return getattr(manager, "_enabled", None) is False


def _capture(app: FastAPI) -> bool:
    return getattr(app.state, "langfuse_capture_text", False) is True


class Record:
    """관측 하나에 숫자·버전·오류 코드를 덧붙인다. 추적이 꺼져 있으면 아무것도 하지 않는다.

    문장(question·answer)은 capture가 참일 때만 붙인다. 기본은 거짓이다.
    """

    def __init__(self, observation: object | None = None, capture: bool = False) -> None:
        self._observation = observation
        self._capture = capture

    def _update(self, **fields: object) -> None:
        if self._observation is None:
            return
        try:
            self._observation.update(**fields)  # type: ignore[attr-defined]
        except Exception:
            logger.warning("Langfuse observation update failed", exc_info=True)

    def metrics(self, metrics: dict | None) -> None:
        """`metadata.execution` 한 단계 형식의 실행 기록(시도·지연·토큰)."""
        if not metrics:
            return
        usage = {
            name: metrics[key]
            for name, key in (("input", "inputTokens"), ("output", "outputTokens"))
            if type(metrics.get(key)) is int
        }
        self._update(
            metadata={"attempts": metrics.get("attempts"), "latencyMs": metrics.get("latencyMs")},
            **({"usage_details": usage} if usage else {}),
        )

    def attempts(self, attempts: int, input_tokens: int | None = None) -> None:
        """임베딩의 시도 횟수와 입력 토큰 수. 토큰 수는 응답이 알려 준 경우에만 있다(추정하지 않는다)."""
        usage = {"usage_details": {"input": input_tokens}} if type(input_tokens) is int else {}
        self._update(metadata={"attempts": attempts}, **usage)

    def candidates(self, relevance: int, famous: int) -> None:
        """검색이 돌려준 후보 수(관련도·유명작)."""
        self._update(metadata={"relevanceCount": relevance, "famousCount": famous})

    def result(self, response: dict) -> None:
        """최종 응답의 요약. 종류·편수·코드만 고른다. 추천 이유·안내 문장·해석·작품 ID는 싣지 않는다."""
        if self._observation is None:
            return
        try:
            code = response.get("messageCode")
            summary = {
                "responseType": response.get("responseType"),
                "resultCount": len(response.get("recommendations") or []),
                "messageCode": code,
                "shortage": response.get("shortage"),
                "fallback": code == "M5",  # 고정 이유로 대체했다
                "backfillCalled": "backfill" in (response["metadata"].get("execution") or {}),  # 보충 AI를 불렀다
            }
        except Exception:
            logger.warning("Langfuse result summary failed", exc_info=True)
            return
        self._update(metadata=summary)

    def failed(self, status: int, code: str) -> None:
        self._update(level="ERROR", status_message=code, metadata={"httpStatus": status, "errorCode": code})

    def status(self, status: int) -> None:
        self._update(metadata={"httpStatus": status})

    def question(self, text: str | None) -> None:
        """사용자 질문. LANGFUSE_CAPTURE_TEXT가 켜져 있을 때만 보낸다."""
        if self._capture and text:
            self._update(input=_sendable(text))

    def answer(self, output: object) -> None:
        """모델 출력 원문. LANGFUSE_CAPTURE_TEXT가 켜져 있을 때만 보낸다. 한글이 그대로 보이게 JSON 문자열로 넘긴다."""
        if not self._capture or output is None:
            return
        try:
            text = json.dumps(output, ensure_ascii=False)
        except (TypeError, ValueError):
            logger.warning("Langfuse output could not be serialized; it is not sent")
            return
        self._update(output=_sendable(text))


@contextmanager
def request_span(app: FastAPI, request_id: str, request_kind: str, follow_up: bool = False) -> Iterator[Record]:
    """요청 하나를 묶는 최상위 관측. 같은 요청 ID는 같은 추적으로 모인다.

    추천 요청에는 대화 ID가 없다. 로컬 도구가 `app.state.langfuse_session`에 대화 이름을 넣어 두면 그동안의 요청을
    한 대화(Langfuse session)로 묶는다. 값은 하나라서 요청을 차례로 보내는 도구에서만 쓴다.
    """
    client = getattr(app.state, "langfuse", None)
    stack = ExitStack()
    observation = None
    if client is not None:
        try:
            session = getattr(app.state, "langfuse_session", None)
            if session:
                from langfuse import propagate_attributes

                stack.enter_context(propagate_attributes(session_id=session))
        except Exception:
            logger.warning("Langfuse session could not be set", exc_info=True)
        try:
            observation = stack.enter_context(
                client.start_as_current_observation(
                    trace_context={"trace_id": client.create_trace_id(seed=request_id)},
                    name="장르 추천" if request_kind == "GENRE" else "후속 질문" if follow_up else "첫 질문",
                    as_type="span",
                    metadata={"requestId": request_id, "requestKind": request_kind},
                )
            )
        except Exception:
            logger.warning("Langfuse request span could not start", exc_info=True)
    try:
        yield Record(observation, _capture(app))
    finally:
        try:
            stack.close()  # 요청에서 난 예외는 그대로 전파된다. 관측을 닫다가 난 오류만 삼킨다
        except Exception:
            logger.warning("Langfuse request span could not end", exc_info=True)


@contextmanager
def search_call(app: FastAPI, function: str) -> Iterator[Record]:
    """검색 함수(DB) 호출 하나. 함수 이름만 싣고 검색 조건·후보는 받지 않는다. 실패하면 오류 코드를 남긴다."""
    client = getattr(app.state, "langfuse", None)
    observation = None
    if client is not None:
        try:
            observation = client.start_observation(name="search", as_type="retriever", metadata={"function": function})
        except Exception:
            logger.warning("Langfuse observation could not start", exc_info=True)
    record = Record(observation)
    try:
        yield record
    except SearchError as exc:
        record.failed(exc.status, exc.code)
        raise
    finally:
        if observation is not None:
            try:
                observation.end()
            except Exception:
                logger.warning("Langfuse observation could not end", exc_info=True)


@contextmanager
def model_call(app: FastAPI, stage: str, model: str, prompt_version: str | None = None) -> Iterator[Record]:
    """Gemini 호출 하나(재시도 포함). stage는 interpret·generate·backfill·embed 같은 단계 이름이다."""
    client = getattr(app.state, "langfuse", None)
    observation = None
    if client is not None:
        try:
            observation = client.start_observation(
                name=stage,
                as_type="embedding" if stage == "embed" else "generation",
                model=model,
                metadata={"promptVersion": prompt_version} if prompt_version else None,
                prompt=getattr(app.state, "langfuse_prompts", {}).get(prompt_version),
            )
        except Exception:
            logger.warning("Langfuse observation could not start", exc_info=True)
    try:
        yield Record(observation, _capture(app))
    finally:
        if observation is not None:
            try:
                observation.end()
            except Exception:
                logger.warning("Langfuse observation could not end", exc_info=True)
