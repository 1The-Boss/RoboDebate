from agents.messages import CritiqueSchema, make_judge_schema, make_rebuttal_parser, parse_claims


def _fails(fn, *a):
    try:
        fn(*a)
    except ValueError as exc:
        return str(exc)
    raise AssertionError("expected ValueError")


def test_critique_claims_normalised():
    out = CritiqueSchema.model_validate({"claims": [{"text": "  clearance is 1.0 ", "metric": "min_clearance", "value": 1, "tool_result_ref": "res_verify_0003"}]})
    assert out["claims"][0] == {"text": "clearance is 1.0", "metric": "min_clearance", "value": 1.0, "tool_result_ref": "res_verify_0003"}


def test_malformed_ref_becomes_none_instead_of_an_error():
    c = parse_claims({"claims": [{"text": "some claim", "tool_result_ref": "trust me"}]})[0]
    assert c["tool_result_ref"] is None and c["metric"] is None and c["value"] is None


def test_claims_capped_at_four_and_validated():
    many = {"claims": [{"text": f"claim number {i}"} for i in range(9)]}
    assert len(parse_claims(many)) == 4
    for bad in ({}, {"claims": []}, {"claims": "x"}, {"claims": [{"text": "hi"}]}, {"claims": [{"text": "valid text", "metric": "colour"}]},
                {"claims": [{"text": "valid text", "value": "high"}]}, {"claims": ["str"]}, "nope"):
        _fails(parse_claims, bad)


def test_rebuttal_parser_checks_claim_index_range():
    parse = make_rebuttal_parser(2)
    ok = parse({"responses": [{"claim_index": 1, "stance": "dispute", "text": "I disagree with that."}], "will_revise": True, "revision_hint": "lower lam"})
    assert ok["will_revise"] is True and ok["responses"][0]["tool_result_ref"] is None
    for bad in ({"responses": [{"claim_index": 2, "stance": "dispute", "text": "I disagree."}]},
                {"responses": [{"claim_index": 0, "stance": "shrug", "text": "I disagree."}]},
                {"responses": [{"claim_index": True, "stance": "dispute", "text": "I disagree."}]},
                {"responses": []}, {"responses": [{"claim_index": 0, "stance": "dispute", "text": "I disagree."}], "will_revise": "yes"}):
        _fails(parse, bad)
    assert parse({"responses": [{"claim_index": 0, "stance": "concede", "text": "You are right."}]})["will_revise"] is False


def _judge_answer(**over):
    scores = {a: {"c1": 7, "c2": 6} for a in ("efficiency", "safety")}
    d = {"winner": "safety", "chosen_verify_ref": "res_verify_0007", "scores": scores, "rationale": "Safety wins on clearance by a clear margin.",
         "quoted_numbers": [{"label": "min", "field": "min_clearance", "value": 2.0, "tool_result_ref": "res_verify_0007"}]}
    d.update(over)
    return d


def test_judge_schema_accepts_good_answer_and_fills_missing_ref():
    S = make_judge_schema(["c1", "c2"], {"efficiency": "res_verify_0005", "safety": "res_verify_0007"})
    v = S.model_validate(_judge_answer())
    assert v["winner"] == "safety" and v["scores"]["safety"] == {"c1": 7.0, "c2": 6.0} and v["quoted_numbers"][0]["value"] == 2.0
    assert S.model_validate(_judge_answer(chosen_verify_ref=None))["chosen_verify_ref"] == "res_verify_0007"
    assert S.schema_name == "JudgeVerdict" and "winner" in S.model_json_schema()["properties"]


def test_judge_schema_rejections():
    S = make_judge_schema(["c1", "c2"], {"efficiency": "res_verify_0005", "safety": "res_verify_0007"})
    bad_scores = {a: {"c1": 7} for a in ("efficiency", "safety")}                 # missing c2
    for bad in (_judge_answer(winner="none"), _judge_answer(winner="hybrid"), _judge_answer(chosen_verify_ref="res_verify_0005"),
                _judge_answer(scores=bad_scores), _judge_answer(scores={"safety": {"c1": 1, "c2": 1}}),
                _judge_answer(scores={a: {"c1": 11, "c2": 1} for a in ("efficiency", "safety")}), _judge_answer(rationale="short"),
                _judge_answer(quoted_numbers=[{"label": "x", "field": "length", "value": "ten", "tool_result_ref": "res_verify_0007"}]),
                _judge_answer(quoted_numbers=[{"label": "x", "field": "length", "value": 10, "tool_result_ref": "oops"}]),
                _judge_answer(quoted_numbers=[{"label": "x", "field": "length", "value": 10, "tool_result_ref": "res_verify_0007"}] * 17), "nope"):
        _fails(S.model_validate, bad)
