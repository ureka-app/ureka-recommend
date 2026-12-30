# ruff: noqa: F811 (다른 시험 파일의 fixture를 이름 그대로 쓴다)
"""Langfuse에서 요청 하나의 흐름과 결과가 읽히는지(이슈 #4). 추천 경로 전체를 가짜 응답으로 돌린다(외부 호출 없음)."""

import asyncio
import json

import httpx
import pytest

from app import observability
from app.embedding import embed
from app.errors import SearchError
from app.main import app
from tests.test_interpret import model_output
from tests.test_observability import attributes, bare_app, deadline, leaked, settings, spans, traced  # noqa: F401
from tests.test_rag_api import body, interpretation
from tests.test_recommend import gen, item_ok, pick
from tests.test_retrieval import genre_body, post, search_picks, valid, world  # noqa: F401
from tests.test_search_v2 import make_result

REASON = "비밀이유QX4 잔잔해서 좋아요."


def meta(span):
    prefix = "metadata."
    return {k.removeprefix(prefix): json.loads(v) for k, v in attributes(span).items() if k.startswith(prefix)}


def summary(span):
    names = ("responseType", "resultCount", "messageCode", "shortage", "fallback", "backfillCalled")
    return tuple(meta(span).get(name) for name in names)


def test_search_is_a_step_of_the_request_with_the_function_and_candidate_counts(world, traced):
    _, client = world([model_output(), search_picks()])
    _, exporter = traced(app)
    valid(post(client, body()))
    by_name, _ = spans(app, exporter)
    search = by_name["search"]
    assert attributes(search)["type"] == "retriever"
    assert meta(search)["function"] == "search_contents_v2"
    assert (meta(search)["relevanceCount"], meta(search)["famousCount"]) == (2, 1)
    assert search.parent.span_id == by_name["첫 질문"].context.span_id
    assert by_name["embed"].end_time <= search.start_time <= search.end_time <= by_name["generate"].start_time


@pytest.mark.parametrize(
    "broken",
    [
        {"db_error": SearchError(503, "COMMON_SERVICE_UNAVAILABLE")},
        {"db_result": lambda spec: {"not": "the contract"}},  # DB는 답했지만 계약과 다르다
    ],
)
def test_a_failed_search_leaves_its_error_code(world, traced, broken):
    _, client = world([model_output()], **broken)
    _, exporter = traced(app)
    assert post(client, body()).status_code == 503
    by_name, _ = spans(app, exporter)
    for name in ("search", "첫 질문"):
        fields = attributes(by_name[name])
        assert (fields["level"], fields["status_message"]) == ("ERROR", "COMMON_SERVICE_UNAVAILABLE")
    assert "relevanceCount" not in meta(by_name["search"]) and "responseType" not in meta(by_name["첫 질문"])


TWO = gen(pick("movie:101"), pick("movie:102"))
CASES = {
    "정상": ([search_picks()], (2, 1), ("RECOMMEND", 3, None, False, False, False)),
    "부족": ([TWO], (2, 0), ("RECOMMEND", 2, None, True, False, False)),
    "0편": ([], (0, 0), ("RECOMMEND", 0, "M1", True, False, False)),
    "대체": ([httpx.Response(400)], (2, 1), ("RECOMMEND", 3, "M5", False, True, False)),
    "보충": ([TWO, {"items": [item_ok("movie:103")]}], (3, 0), ("RECOMMEND", 3, None, False, False, True)),
}


@pytest.mark.parametrize("case", CASES)
def test_the_request_shows_how_it_ended(world, traced, case):
    replies, (relevance, famous), expected = CASES[case]
    _, client = world([model_output(), *replies], db_result=lambda spec: make_result(spec, relevance, famous, 0.0))
    _, exporter = traced(app)
    valid(post(client, body()))
    by_name, _ = spans(app, exporter)
    assert summary(by_name["첫 질문"]) == expected


def test_reasons_and_content_ids_are_not_sent_even_with_the_text_switch(world, traced):
    picks = gen(pick("movie:101", reason=REASON), pick("movie:102"), pick("movie:121", "famous"))
    _, client = world([model_output(), picks])
    _, exporter = traced(app, langfuse_capture_text=True)
    data = valid(post(client, body()))
    assert data["recommendations"][0]["reason"] == REASON
    _, finished = spans(app, exporter)
    assert not leaked(finished, "비밀이유QX4", "movie:101", *(item["contentId"] for item in data["recommendations"]))


def test_request_names_tell_first_follow_up_and_genre_apart(world, traced):
    previous = interpretation()
    for payload, replies, name in (
        (body(), [model_output(), search_picks()], "첫 질문"),
        (body(previousInterpretation=previous), [model_output(intent="refine"), search_picks()], "후속 질문"),
        (genre_body(), [search_picks()], "장르 추천"),
    ):
        _, client = world(replies)
        _, exporter = traced(app)
        valid(post(client, payload))
        _, finished = spans(app, exporter)
        assert [span.name for span in finished if span.parent is None or "metadata.requestId" in attributes(span)] == [
            name
        ]
        asyncio.run(observability.stop(app))


def test_requests_of_one_conversation_share_a_session_only_when_a_tool_names_it(traced):
    application, exporter = traced()

    def request(number):
        with observability.request_span(application, f"req-{number}", "CHAT"):
            with observability.search_call(application, "search_contents_v2"):
                pass

    request(1)
    application.state.langfuse_session = "talk-1"
    request(2)
    request(3)
    application.state.langfuse_session = None
    request(4)  # 이름을 지우면 다음 요청에 남지 않는다
    _, finished = spans(application, exporter)
    sessions = {}
    for span in finished:
        sessions.setdefault(format(span.context.trace_id, "032x"), set()).add(span.attributes.get("session.id"))
    make = application.state.langfuse.create_trace_id
    assert [sessions[make(seed=f"req-{n}")] for n in range(1, 5)] == [{None}, {"talk-1"}, {"talk-1"}, {None}]


@pytest.mark.parametrize("usage,expected", [({"usageMetadata": {"promptTokenCount": 11}}, {"input": 11}), ({}, None)])
def test_embedding_tokens_are_recorded_only_when_the_reply_has_them(traced, usage, expected):
    application, exporter = traced()
    reply = {"embedding": {"values": [1.0] + [0.0] * 1023}, **usage}
    application.state.embedding_transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    asyncio.run(embed(application, settings(), "질문", deadline(), "req-tokens"))
    by_name, _ = spans(application, exporter)
    recorded = attributes(by_name["embed"]).get("usage_details")
    assert (json.loads(recorded) if recorded else None) == expected


class Broken:
    """모든 호출이 실패하는 클라이언트."""

    def __getattr__(self, name):
        raise RuntimeError("langfuse is broken")


def test_a_broken_client_does_not_change_the_response(world):
    answers = []
    for client_object in (None, Broken()):
        _, client = world([model_output(), search_picks()])
        app.state.langfuse, app.state.langfuse_session = client_object, "talk-broken"
        try:
            data = valid(post(client, body()))
        finally:
            app.state.langfuse = None
            del app.state.langfuse_session
        data["metadata"].pop("execution")  # 걸린 시간은 돌릴 때마다 다르다
        answers.append(data)
    assert answers[0] == answers[1] and len(answers[0]["recommendations"]) == 3


def test_search_errors_pass_through_when_tracing_is_off():
    with pytest.raises(SearchError) as error:
        with observability.search_call(bare_app(), "search_contents_v2"):
            raise SearchError(504, "AI_TIMEOUT")
    assert (error.value.status, error.value.code) == (504, "AI_TIMEOUT")
