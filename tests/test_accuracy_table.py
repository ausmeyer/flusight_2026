import json
import re
import shutil
import subprocess

import pandas as pd
import pytest

from mighte.contract import CATEGORIES, ED, HOSP, TREND
from mighte.report import TEMPLATE, submission_counts


NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is needed to execute dashboard JavaScript")


def render(scores, *, target=HOSP, horizon="all", sort="Model", direction=1, models=None,
           minimum=0, counts=None, weeks=1, scope="states"):
    selection = TEMPLATE[TEMPLATE.index("const selectedModels="):TEMPLATE.index("let selectionGroup=")]
    table = TEMPLATE[TEMPLATE.index("const mean=rows=>"):TEMPLATE.index("['reference','target','location','history'].forEach")]
    harness = r'''
const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
const D={scores:input.scores,comparison_baseline:'FluSight-baseline',trend_baseline:'FluSight-baseline_cat',
submission_weeks:input.weeks,submission_counts:input.counts??input.scores.map(r=>({...r,count:1})),
submission_locations:{[input.target]:['01','US','72']}};
const TREND='wk flu hosp rate change',PEAK_WEEK='peak week inc flu hosp',PEAK_HEIGHT='peak inc flu hosp';
const inputs=[...new Set(D.scores.map(r=>r.model_id))].map(value=>({value,checked:input.models===null||input.models.includes(value)}));
const controls={target:{value:input.target},scope:{value:input.scope},horizon:{value:input.horizon},accuracy:{},location:{value:'01'},'accuracy-card':{},
'min-submissions':{value:String(input.minimum)},'submission-note':{},
models:{querySelectorAll:()=>[{value:'Other',checked:true}]},
'accuracy-models':{getAttribute:()=> 'Accuracy models',querySelectorAll:selector=>inputs.filter(box=>
    (!selector.includes(':checked')||box.checked)&&(!selector.includes(':disabled')||!box.disabled))},
'accuracy-model-picker':{querySelector:()=>({setAttribute(){}})}};
const el=id=>controls[id],esc=value=>String(value);
'''
    actions = r'''
el('min-submissions').value='0';
el('horizon').value='all';
table();
el('min-submissions').value=String(input.minimum);
el('horizon').value=input.horizon;
accuracySort={label:input.sort,direction:input.direction};
table();
console.log(el('accuracy').innerHTML);
'''
    result = subprocess.run([NODE, "-e", harness + selection + table + actions],
                            input=json.dumps({"scores": scores, "target": target, "horizon": horizon,
                                              "minimum": minimum, "counts": counts, "weeks": weeks, "scope": scope,
                                              "sort": sort, "direction": direction, "models": models}),
                            text=True, capture_output=True, check=True)
    html = result.stdout
    headers = re.findall(r'data-sort="([^"]+)"', html)
    body = html.partition("<tbody>")[2].partition("</tbody>")[0]
    rows = [re.findall(r'<td class="([^"]*)">([^<]*)</td>', row) for row in re.findall(r"<tr>(.*?)</tr>", body)]
    if rows:
        assert '<th scope="col">Rank</th><th scope="col" aria-sort=' in html
        assert re.findall(r'<tr><td>(\d+)</td>', body) == [str(i) for i in range(1, len(rows) + 1)]
    return headers, rows, html


def weekly_scores(target=HOSP, scale=1):
    return [{"model_id": model, "target": target, "location": "01", "reference_date": "2026-10-10",
             "target_end_date": f"2026-10-{10 + 7 * h}", "horizon": h, "ae": error * scale, "wis": error * scale,
             "wis_log1p": error * scale / 10, "coverage_50": 1, "coverage_80": 1, "coverage_95": 1}
            for model, errors in [("MIGHTE-Base", [2., 10.]), ("FluSight-baseline", [4.]), ("Other", [4., 1.])]
            for h, error in enumerate(errors)]


def test_counts_use_closed_weeks_and_complete_forecasts_without_requiring_outcomes(forecast):
    first = forecast.assign(model_id="A")
    next_dates = pd.to_datetime(first.target_end_date) + pd.Timedelta(weeks=1)
    later = first.assign(reference_date="2026-10-17", target_end_date=next_dates.dt.strftime("%Y-%m-%d"))
    trend = first.iloc[:5].assign(target=TREND, output_type="pmf", output_type_id=CATEGORIES, value=.2)
    archive = pd.concat([first, later.iloc[:-1], trend, trend.iloc[:-1].assign(model_id="B")])
    assert submission_counts(archive, []) == []
    closed = submission_counts(archive, ["2026-10-10"])
    assert len(closed) == 5 and all(row["count"] == 1 for row in closed)
    both = submission_counts(archive, ["2026-10-10", "2026-10-17"])
    assert {(r["target"], r["horizon"]): r["count"] for r in both} == {
        (HOSP, 0): 2, (HOSP, 1): 2, (HOSP, 2): 2, (HOSP, 3): 1, (TREND, 0): 1}


@pytest.mark.parametrize("target", [HOSP, ED, TREND])
def test_minimum_includes_exact_cutoff_and_counts_missing_weeks_and_locations(target):
    scores = weekly_scores(target)[:1]
    counts = [{**scores[0], "horizon": h, "count": n} for h, n in enumerate([2, 2, 1, 1])]

    def filtered(**kwargs):
        return render(scores, target=target, counts=counts, weeks=2, **kwargs)

    _, rows, _ = filtered(minimum=75)
    assert [cell[1] for cell in rows[0][:3]] == ["MIGHTE-Base", "75%", "1"]
    assert "No scored models meet" in filtered(minimum=80)[2]
    assert "No scored models meet" in filtered(minimum=40, scope="states_pr")[2]
    assert filtered(horizon="0", minimum=100)[1][0][1][1] == "100%"


def test_minimum_changes_relative_comparisons_but_preserves_the_baseline():
    scores = weekly_scores()
    counts = [{**scores[0], "horizon": h, "count": 1} for h in range(4)]
    counts += [{**r, "count": 1} for r in scores[2:]]
    headers, rows, _ = render(scores, counts=counts, minimum=75)
    assert len(rows) == 1 and rows[0][0][1] == "MIGHTE-Base"
    assert rows[0][headers.index("Rel WIS")][1] == "0.5"
    assert rows[0][headers.index("WIS Skill")][1] == "50.0%"
    _, sorted_rows, _ = render(scores, counts=counts, sort="Submitted")
    assert [row[1][1] for row in sorted_rows] == ["25%", "50%", "100%"]


@pytest.mark.parametrize("target,scale,mae,filtered_mae", [(HOSP, 1, "6", "2"), (ED, 1e-5, "0.00006", "0.00002")])
def test_weekly_table_order_metrics_and_sorting(target, scale, mae, filtered_mae):
    scores = weekly_scores(target, scale)
    headers, rows, html = render(scores, target=target, sort="MAE Skill", direction=-1)
    assert headers == ["Model", "Submitted", "N", "Matched", "MAE", "Rel MAE", "MAE Skill", "Mean WIS",
                       "Rel WIS", "Rel log-WIS", "WIS Skill", "50% coverage", "80% coverage", "95% coverage"]
    assert rows[0][0][1] == "MIGHTE-Base"
    assert [cell[1] for cell in rows[0][1:8]] == ["50%", "2", "1", mae, "0.843", "50.0%", mae]
    assert rows[0][6][0] == rows[0][10][0] == "positive"
    assert 'aria-sort="descending"><button type="button" data-sort="MAE Skill"' in html
    _, filtered, _ = render(scores, target=target, horizon="0")
    base = next(row for row in filtered if row[0][1] == "MIGHTE-Base")
    assert [cell[1] for cell in base[1:8]] == ["100%", "1", "1", filtered_mae, "0.5", "50.0%", filtered_mae]


@pytest.mark.parametrize("baseline_errors", [None, 0])
def test_mae_baseline_missing_or_zero_is_not_reported_as_skill(baseline_errors):
    scores = [row for row in weekly_scores() if row["model_id"] == "MIGHTE-Base"]
    if baseline_errors is not None:
        scores += [{**row, "model_id": "FluSight-baseline", "ae": 0, "wis": 0, "wis_log1p": 0}
                   for row in list(scores)]
    _, rows, _ = render(scores)
    base = next(row for row in rows if row[0][1] == "MIGHTE-Base")
    assert base[5] == ("", "—") and base[6] == ("", "—")


def test_accuracy_selection_filters_rows_without_changing_baseline_comparisons():
    scores = weekly_scores()
    _, all_rows, _ = render(scores)
    _, selected_rows, _ = render(scores, models=["MIGHTE-Base"])
    assert selected_rows == [row for row in all_rows if row[0][1] == "MIGHTE-Base"]
    assert selected_rows[0][6] == ("positive", "50.0%")


def test_rank_follows_current_order_after_sorting_and_filtering():
    scores = weekly_scores()
    _, ascending, _ = render(scores, sort="Mean WIS")
    assert [row[0][1] for row in ascending] == ["Other", "FluSight-baseline", "MIGHTE-Base"]
    _, descending, _ = render(scores, sort="Mean WIS", direction=-1, minimum=50)
    assert [row[0][1] for row in descending] == ["MIGHTE-Base", "Other"]
    _, tied, _ = render(scores, sort="50% coverage", models=["Other", "MIGHTE-Base"])
    assert [row[0][1] for row in tied] == ["MIGHTE-Base", "Other"]


def test_dashboard_scores_models_that_only_overlap_via_the_baseline():
    scores = [{**weekly_scores()[0], "model_id": model, "horizon": horizon,
               "target_end_date": ["2026-10-10", "2026-10-17"][horizon],
               "ae": error, "wis": error, "wis_log1p": error / 10}
              for model, horizon, error in [("Early", 0, 2), ("Late", 1, 8),
                                            ("FluSight-baseline", 0, 4), ("FluSight-baseline", 1, 4)]]
    headers, rows, _ = render(scores)
    for column in ["Rel MAE", "Rel WIS", "Rel log-WIS"]:
        assert {row[0][1]: row[headers.index(column)][1] for row in rows} == {
            "Early": "0.707", "Late": "1.414", "FluSight-baseline": "1"}
    assert "Comparison baseline" not in TEMPLATE


def test_trend_table_retains_categorical_metrics_and_skill_color():
    scores = [{**weekly_scores()[0], "target": TREND, "model_id": model, "rps": rps,
               "brier": .3, "log_score": .4, "accuracy": .5, "absolute_category_error": .6,
               "zero_observed_probability": 0}
              for model, rps in [("MIGHTE-Base", .2), ("FluSight-baseline_cat", .4)]]
    headers, rows, _ = render(scores, target=TREND)
    assert headers == ["Model", "Submitted", "N", "Matched", "RPS", "RPS skill", "Brier", "Log score",
                       "Category accuracy", "Category error", "Zero-probability outcomes"]
    base = next(row for row in rows if row[0][1] == "MIGHTE-Base")
    assert [cell[1] for cell in base[4:]] == ["0.2", "50.0%", "0.3", "0.4", "50.0%", "0.6", "0.0%"]
    assert base[headers.index("RPS skill")] == ("positive", "50.0%")
